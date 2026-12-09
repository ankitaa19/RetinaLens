"""Validation-only clinical explanation evidence for an image-only release model."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

from retinaiq.explain import explain
from retinaiq.images import decode
from retinaiq.kaggle_release import rank, validation_evidence
from retinaiq.metrics import temperature
from retinaiq.models import load_model
from retinaiq.study import FEATURES, digest


def run(runs, release, manifest, raw, out, examples):
    """Explain a validation-selected multimodal candidate without reading held-out rows."""
    release = Path(release)
    lock = json.loads((release / "selection-lock.json").read_text())
    frame = pd.read_csv(manifest, dtype={"id_code": str})
    validation = frame[frame.split == "validation"]
    if digest(Path(manifest)) != lock["split_sha"]:
        raise ValueError("Supplementary explanations require the release manifest")
    if lock["config"]["multimodal"]:
        return None
    comparisons = json.loads((release / "candidate-comparison.json").read_text())
    candidates = [row for row in comparisons if row["config"]["multimodal"]
                  and row["split_sha"] == lock["split_sha"] and row["before"]["qwk"] is not None
                  and row["selection_cpu_p95_ms"] <= lock["cpu_p95_budget_ms"]]
    if not candidates:
        raise ValueError("No validation-eligible multimodal candidate is available for clinical explanations")
    chosen = min(candidates, key=rank)
    candidate = Path(runs) / chosen["version"]
    model, checkpoint = load_model(candidate / "model.pt")
    if not checkpoint["config"]["multimodal"] or checkpoint["split_sha"] != lock["split_sha"]:
        raise ValueError("Supplementary candidate metadata does not match validation evidence")
    logits, labels = validation_evidence(candidate / "validation-logits.npz", validation)
    checkpoint = dict(checkpoint, temperature=temperature(logits, labels))
    probability = softmax(logits / checkpoint["temperature"], axis=1)
    predicted = probability.argmax(1)
    wrong = np.flatnonzero(predicted != labels)
    correct = np.flatnonzero(predicted == labels)
    order = list(wrong[np.argsort(-probability[wrong].max(1))]) + list(correct[np.argsort(validation.iloc[correct].id_code.to_numpy())])
    selected = order[:examples]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    records, shap_values = [], []
    for index in selected:
        row = validation.iloc[int(index)]
        target = int(predicted[index])
        methods = ("gradcam", "lime", "shap", "lime-clinical")
        generated = {}
        for method in methods:
            result = explain(model, checkpoint, decode(Path(raw) / "train_images" / row.file),
                             [row[key] for key in FEATURES], target, method)
            name = f"supplementary-{row.id_code}-{method}.json"
            (out / name).write_text(json.dumps({**result, "model_version": chosen["version"],
                                                 "split": "validation", "supplementary": True}, indent=2))
            generated[method] = name
            if method == "shap":
                shap_values.append(result["contributions"])
        records.append(dict(sample=row.id_code, actual=int(row.diagnosis), predicted=target,
                            confidence=float(probability[index].max()), explanations=generated))
    global_shap = {name: float(np.mean([abs(item[name]) for item in shap_values]))
                   for name in shap_values[0]} if shap_values else {}
    summary = dict(kind="supplementary_validation_multimodal", split="validation", model_version=chosen["version"],
                   checkpoint_sha256=digest(candidate / "model.pt"), temperature=checkpoint["temperature"],
                   selection="fixed validation ranking restricted to eligible multimodal candidates",
                   cases=records, global_mean_absolute_shap=global_shap,
                   limitations="Simulated clinical features. Supplementary model is not the image-only release model.")
    (out / "supplementary-clinical-explanation-summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--release", type=Path, default=Path("artifacts/v2-release"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests-v2/splits.csv"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/final"))
    parser.add_argument("--examples", type=int, default=8, choices=range(1, 21))
    run(**vars(parser.parse_args()))
