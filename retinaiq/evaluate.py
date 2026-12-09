"""Evaluate a validation-selected candidate once on the held-out partition."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from torch.utils.data import DataLoader

from retinaiq.images import decode
from retinaiq.metrics import bootstrap_qwk, operating_metrics, quality_flags, summarize
from retinaiq.models import Retinas, load_model, transform_clinical
from retinaiq.preflight import V2_MANIFEST
from retinaiq.study import FEATURES, digest
from retinaiq.train import batches


def failures(rows, probabilities, report, quality_review, reference=None, image_probabilities=None):
    records = []
    for index, (row, scores) in enumerate(zip(rows.to_dict("records"), probabilities)):
        actual, predicted = row["diagnosis"], int(scores.argmax())
        confidence = float(scores.max())
        categories = []
        if actual >= 2 > predicted:
            categories.append("false_negative")
        if predicted >= 2 > actual:
            categories.append("false_positive")
        if actual != predicted:
            categories.append("adjacent_grade" if abs(actual-predicted) == 1 else "large_grade_error")
            if confidence >= .8:
                categories.append("overconfident_error")
        if actual >= 3 and predicted < actual:
            categories.append("severe_underestimation")
        if reference is not None and any(
            row[key] < limits[0] or row[key] > limits[1] for key, limits in reference.items()
        ):
            categories.append("outside_training_quality_range")
        if image_probabilities is not None and int(image_probabilities[index].argmax()) != predicted:
            categories.append("modality_disagreement")
        if quality_review[index]:
            categories.append("poor_quality")
        if confidence < report["abstain_below"]:
            categories.append("low_confidence")
        if categories:
            records.append(dict(sample=row["id_code"], actual=actual, predicted=predicted,
                                confidence=confidence, probabilities=scores.tolist(), categories=categories,
                                quality={k: row[k] for k in ("brightness", "contrast", "blur", "flags")},
                                version=report["version"], review="unreviewed", notes="Automated flags",
                                explanations={}))
    return records


def run(args):
    candidate, out, raw = map(Path, (args.candidate, args.out, args.raw))
    report = json.loads((candidate / "validation.json").read_text())
    if report["phase"] != "validation" or digest(Path(args.manifest)) != report["split_sha"]:
        raise ValueError("Holdout evaluation requires a full candidate and its original split")
    lock = None
    if report["config"].get("dataset_version") == "v2" and (
            report["baseline"] or not report["config"].get("defer_calibration")):
        raise ValueError("The v2 holdout is reserved for the validation-selected locked CNN")
    if report["config"].get("defer_calibration"):
        if report["config"].get("dataset_version") == "v2":
            from retinaiq.preflight import approved_policy
            if report["split_sha"] != approved_policy()["manifest_sha"]:
                raise ValueError("v2 evaluation requires the approved dataset manifest")
        lock = json.loads((candidate / "selection-lock.json").read_text())
        if (lock["checkpoint_sha"] != digest(candidate / "model.pt")
                or lock["validation_sha"] != digest(candidate / "validation.json")
                or lock["split_sha"] != report["split_sha"] or lock["version"] != report["version"]
                or lock["config"] != report["config"] or report["temperature"] is None):
            raise ValueError("Held-out evaluation requires the locked, calibrated release")
        if getattr(args, "confirm_lock", None) != digest(candidate / "selection-lock.json"):
            raise ValueError("Explicit confirmation requires --confirm-lock with the reviewed release SHA-256")
        if (lock["operating_policy"] != report["operating_policy"]
                or args.explanations != lock["evaluation"]["explanations"] or args.image_control):
            raise ValueError("Evaluation settings differ from the release lock")
    if (out / "evaluation.json").exists():
        raise FileExistsError("Evaluation already exists. Preserve the original holdout report.")
    frame = pd.read_csv(args.manifest, dtype={"id_code": str})
    test = frame[frame.split == "test"]
    labels = test.diagnosis.to_numpy()
    model = checkpoint = None
    if report["baseline"]:
        baseline = json.loads((candidate / "baseline.json").read_text())
        if baseline["kind"] == "majority":
            logits = np.tile(np.log(np.maximum(baseline["probabilities"], 1e-12)), (len(test), 1))
        else:
            clinical = transform_clinical(test[FEATURES], baseline["scaler"])
            logits = clinical @ np.asarray(baseline["coefficients"]).T + baseline["intercepts"]
    else:
        model, checkpoint = load_model(candidate / "model.pt")
        if lock and (checkpoint["operating_policy"] != lock["operating_policy"]
                     or checkpoint["split_sha"] != lock["split_sha"]
                     or checkpoint["temperature"] != report["temperature"]
                     or checkpoint["abstain_below"] != report["abstain_below"]):
            raise ValueError("Checkpoint metadata differs from the locked release")
        torch.set_num_threads(2)
        loader = DataLoader(Retinas(test, raw, checkpoint["config"], checkpoint["scaler"]),
                            batch_size=checkpoint["config"]["batch"])
        logits, _, _ = batches(model, loader, torch.nn.CrossEntropyLoss(), torch.device("cpu"))
    before = softmax(logits, axis=1)
    after = softmax(logits / report["temperature"], axis=1)
    controls = None
    if args.image_control:
        control, metadata = load_model(Path(args.image_control))
        if (metadata["split_sha"] != report["split_sha"] or metadata["config"]["smoke"]
                or metadata["config"]["multimodal"] or model is None or model.clinical is None
                or any(metadata["config"][key] != checkpoint["config"][key]
                       for key in ("backbone", "size", "enhanced"))):
            raise ValueError("The modality comparison needs a matched full image-only checkpoint")
        control_loader = DataLoader(Retinas(test, raw, metadata["config"], metadata["scaler"]),
                                    batch_size=metadata["config"]["batch"])
        control_logits, _, _ = batches(control, control_loader, torch.nn.CrossEntropyLoss(), torch.device("cpu"))
        controls = softmax(control_logits / metadata["temperature"], axis=1)
    reference = {key: frame.loc[frame.split == "train", key].quantile([.005, .995]).tolist()
                 for key in ("brightness", "contrast", "blur", "dark_fraction")}
    quality_review = quality_flags(test, lock["operating_policy"]["quality_rule"]) if lock else test.review.to_numpy()
    error_rows = failures(test, after, report, quality_review, reference, controls)
    out.mkdir(parents=True, exist_ok=True)
    if args.explanations and model is not None:
        from retinaiq.explain import explain
        index = test.set_index("id_code")
        examples = sorted(error_rows, key=lambda row: (row["actual"] == row["predicted"], -row["confidence"]))
        correct = test.loc[labels == after.argmax(axis=1)].head(args.explanations).to_dict("records")
        reference_cases = [dict(sample=row["id_code"], predicted=row["diagnosis"], explanations={})
                           for row in correct]
        shap_values = []
        for record in [*examples[:args.explanations], *reference_cases]:
            row = index.loc[record["sample"]]
            methods = ["gradcam", "lime"] + (["shap", "lime-clinical"] if model.clinical is not None else [])
            for method in methods:
                explanation = explain(model, checkpoint, decode(raw / "train_images" / row["file"]),
                                      [row[key] for key in FEATURES], record["predicted"], method)
                path = f'{record["sample"]}-{method}.json'
                (out / path).write_text(json.dumps(explanation))
                record["explanations"][method] = path
                if method == "gradcam" and explanation.get("attention_status") == "unavailable_empty":
                    record["categories"].append("unavailable_explanation")
                if method == "shap":
                    shap_values.append(explanation["contributions"])
        summary = {}
        if shap_values:
            summary = {name: float(np.mean([abs(item[name]) for item in shap_values]))
                       for name in shap_values[0]}
        (out / "explanation-summary.json").write_text(json.dumps(
            dict(model_version=report["version"], split="test", correct_examples=reference_cases, selected_cases=len(shap_values),
                 mean_absolute_shap=summary), indent=2))
    prediction_records(test, before, after, quality_review, report["abstain_below"]).to_csv(
        out / "predictions.csv", index=False)
    (out / "errors.json").write_text(json.dumps(error_rows, indent=2))
    result = dict(version=report["version"], split="test", split_sha=report["split_sha"],
                  checkpoint_sha=digest(candidate / "model.pt") if model is not None else None,
                  before=summarize(labels, before), after=summarize(labels, after),
                  qwk_group_bootstrap_95=bootstrap_qwk(labels, after, test.group.to_numpy()),
                  operating=operating_metrics(labels, after, quality_review, report["abstain_below"]),
                  release_lock_sha=digest(candidate / "selection-lock.json") if lock else None,
                  confidence_coverage=float((after.max(axis=1) >= report["abstain_below"]).mean()))
    plot_evaluation(result, out / "evaluation.png")
    (out / "evaluation.json").write_text(json.dumps(result, indent=2))


def prediction_records(rows, before, after, quality_review, cutoff):
    records = rows[["id_code", "diagnosis"]].copy()
    records["predicted_grade"] = after.argmax(axis=1)
    records["confidence"] = after.max(axis=1)
    records["quality_review"] = quality_review
    records["review"] = quality_review | (after.max(axis=1) < cutoff)
    for grade in range(5):
        records[f"original_probability_{grade}"] = before[:, grade]
        records[f"probability_{grade}"] = after[:, grade]
    return records


def plot_evaluation(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (cal, hist, matrix) = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    cal.plot([0, 1], [0, 1], "--", color="gray")
    for label in ("before", "after"):
        data = result[label]
        cal.plot([b["probability"] for b in data["reliability"]], [b["accuracy"] for b in data["reliability"]],
                 "o-", label=label)
        hist.step(np.arange(10)/10, data["confidence_histogram"], where="post", label=label)
    cal.set(xlabel="Confidence", ylabel="Observed accuracy", title="Reliability")
    cal.legend()
    hist.set(xlabel="Confidence bin", ylabel="Images", title="Confidence distribution")
    hist.legend()
    matrix.imshow(result["after"]["confusion"], cmap="Greens")
    for i, row in enumerate(result["after"]["confusion"]):
        for j, count in enumerate(row):
            matrix.text(j, i, str(count), ha="center", va="center")
    matrix.set(xlabel="Predicted grade", ylabel="Actual grade", title="Confusion matrix")
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--out", default="artifacts/final")
    parser.add_argument("--manifest", default=V2_MANIFEST)
    parser.add_argument("--raw", default="data/raw")
    parser.add_argument("--explanations", type=int, default=0)
    parser.add_argument("--image-control")
    parser.add_argument("--confirm-lock")
    run(parser.parse_args())
