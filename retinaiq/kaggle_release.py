"""Rank frozen validation candidates and calibrate only the selected checkpoint."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

from retinaiq.evaluate import plot_evaluation, prediction_records
from retinaiq.metrics import choose_review_policy, operating_metrics, summarize, temperature
from retinaiq.models import load_model
from retinaiq.preflight import V2_MANIFEST, approved_policy
from retinaiq.study import digest
from retinaiq.train import benchmark, save_checkpoint


def rank(row):
    metrics = row["before"]
    return (-metrics["qwk"], -metrics["referable_recall"], -float(np.mean(metrics["recall"][3:])),
            -metrics["macro_recall"], row["selection_cpu_p95_ms"], row["version"])


def release(runs, out, manifest, policy_path, explanations=0):
    split_sha = approved_policy()["manifest_sha"]
    if digest(manifest) != split_sha:
        raise ValueError("Expected the frozen RetinaIQ split")
    policy = json.loads(policy_path.read_text())
    out.mkdir(parents=True, exist_ok=True)
    if (out / "selection-lock.json").exists():
        raise FileExistsError("Selection already locked")
    validation = pd.read_csv(manifest, dtype={"id_code": str}).query('split == "validation"')
    reports = []
    for name in policy["candidate_versions"]:
        candidate = runs / name
        report = json.loads((candidate / "validation.json").read_text())
        weights = candidate / "model.pt"
        logits = candidate / "validation-logits.npz"
        backbone, variant = name.split("-")
        if (report["phase"] != "validation" or report["split_sha"] != split_sha or report["version"] != name
                or report["temperature"] is not None or digest(weights) != report["checkpoint_sha"]
                or digest(logits) != report["validation_logits_sha"]):
            raise ValueError(f"Invalid candidate evidence for {name}")
        model, checkpoint = load_model(weights)
        config = checkpoint["config"]
        if (config != report["config"] or config["smoke"] or config["backbone"] != backbone
                or config["enhanced"] != (variant != "baseline")
                or config["multimodal"] != (variant == "multimodal") or config["size"] != 224):
            raise ValueError(f"Unexpected architecture or transform for {name}")
        scores, labels = validation_evidence(logits, validation)
        report["before"] = summarize(labels, softmax(scores, axis=1))
        report["selection_benchmark"] = benchmark(model, config, weights)
        report["selection_cpu_p95_ms"] = report["selection_benchmark"]["cpu_p95_ms"]
        reports.append(report)
    eligible = [row for row in reports if row["before"]["qwk"] is not None and
                row["selection_cpu_p95_ms"] <= policy["max_cpu_p95_ms"]]
    if not eligible:
        raise ValueError("No candidate met the fixed CPU budget on this host")
    winner = min(eligible, key=rank)
    chosen = runs / winner["version"]
    logits, labels = validation_evidence(chosen / "validation-logits.npz", validation)
    temp = temperature(logits, labels)
    before = softmax(logits, axis=1)
    calibrated = softmax(logits/temp, axis=1)
    quality_rule, quality_review, cutoff = choose_review_policy(
        validation, labels, calibrated, policy["minimum_confidence_coverage"])
    operating_policy = dict(temperature=temp, abstain_below=cutoff, quality_rule=quality_rule,
                            referable_grade=2, confidence="maximum calibrated grade probability",
                            review="quality flag or low confidence", quality_policy="validation choice of blur minimum 15, 20 or 25; all other ingestion thresholds fixed")
    _, checkpoint = load_model(chosen / "model.pt")
    checkpoint.update(temperature=temp, abstain_below=cutoff, operating_policy=operating_policy)
    save_checkpoint(checkpoint, out / "model.pt")
    calibrated_report = dict(winner, temperature=temp, abstain_below=cutoff, after=summarize(labels, calibrated),
                             validation_coverage=float(((calibrated.max(axis=1) >= cutoff) & ~quality_review).mean()),
                             operating=operating_metrics(labels, calibrated, quality_review, cutoff),
                             operating_policy=operating_policy,
                             checkpoint_sha=digest(out / "model.pt"))
    report_path = out / "validation.json"
    prediction_records(validation, before, calibrated, quality_review, cutoff).to_csv(
        out / "validation-predictions.csv", index=False)
    plot_evaluation(calibrated_report, out / "validation-calibration.png")
    report_path.write_text(json.dumps(calibrated_report, indent=2, allow_nan=False))
    selection = dict(candidate=str(chosen), version=winner["version"], split_sha=split_sha,
                     policy=policy, cpu_p95_ms=winner["selection_cpu_p95_ms"],
                     cpu_p95_budget_ms=policy["max_cpu_p95_ms"], validation_qwk=winner["before"]["qwk"],
                     validation_referable_recall=winner["before"]["referable_recall"],
                     selection="CPU p95 budget, then QWK, referable recall, mean grade 3–4 recall, macro recall and latency",
                     candidates=[{"version": row["version"], "rank_values": rank(row) if row["before"]["qwk"] is not None else None,
                                  "checkpoint_sha": row["checkpoint_sha"]} for row in reports],
                     config=checkpoint["config"], validation_sha=digest(report_path),
                     operating_policy=operating_policy,
                     evaluation={"split": "test", "device": "cpu", "bootstrap_draws": 300,
                                 "bootstrap_seed": 41, "explanations": explanations},
                     policy_sha=digest(policy_path),
                     checkpoint_sha=calibrated_report["checkpoint_sha"])
    (out / "candidate-comparison.json").write_text(json.dumps(reports, indent=2, allow_nan=False))
    pending = out / "selection-lock.tmp"
    pending.write_text(json.dumps(selection, indent=2, allow_nan=False))
    pending.replace(out / "selection-lock.json")
    print(f"Locked {winner['version']} in {out}")


def validation_evidence(path, validation):
    with np.load(path, allow_pickle=False) as evidence:
        scores, labels = evidence["logits"], evidence["labels"]
        if not (np.array_equal(evidence["ids"], validation.id_code)
                and np.array_equal(labels, validation.diagnosis)
                and scores.shape == (len(validation), 5) and np.isfinite(scores).all()):
            raise ValueError("Validation logits do not match the frozen validation rows")
    return scores, labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/v2-release"))
    parser.add_argument("--manifest", type=Path, default=V2_MANIFEST)
    parser.add_argument("--policy-path", type=Path, default=Path("configs/kaggle-selection.json"))
    parser.add_argument("--explanations", type=int, default=0, choices=range(0, 21),
                        help="Precommitted held-out explanation count. Requires review before evaluation.")
    release(**vars(parser.parse_args()))
