"""Read-only consistency audit for imported RetinaLens final evidence."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from retinaiq.metrics import summarize
from retinaiq.study import digest


def run(artifacts, out):
    artifacts, out = Path(artifacts), Path(out)
    final, release = artifacts / "final", artifacts / "v2-release"
    lock = json.loads((release / "selection-lock.json").read_text())
    evaluation = json.loads((final / "evaluation.json").read_text())
    validation = json.loads((release / "validation.json").read_text())
    rows = list(csv.DictReader((final / "predictions.csv").open()))
    labels = np.array([int(row["diagnosis"]) for row in rows])
    probabilities = np.array([[float(row[f"probability_{grade}"]) for grade in range(5)] for row in rows])
    recalculated = summarize(labels, probabilities)
    primary = [path for path in final.glob("*-gradcam.json") if not path.name.startswith("supplementary-")]
    primary_ids = {path.name.removesuffix("-gradcam.json") for path in primary}
    primary_lime_ids = {path.name.removesuffix("-lime.json") for path in final.glob("*-lime.json")
                        if not path.name.startswith("supplementary-")}
    summary = json.loads((final / "explanation-summary.json").read_text())
    supplementary = json.loads((final / "supplementary-clinical-explanation-summary.json").read_text())
    errors = json.loads((final / "errors.json").read_text())
    error_ids = {item["sample"] for item in errors}
    correct_ids = {item["sample"] for item in summary.get("correct_examples", [])}
    result = dict(
        schema="retinalens-final-evidence-audit-v1",
        immutable_source=True,
        lock_sha256=digest(release / "selection-lock.json"),
        checkpoint_sha256=digest(release / "model.pt"),
        selected_model=lock["version"],
        heldout_rows=len(rows),
        prediction_probabilities_normalized=bool(np.allclose(probabilities.sum(1), 1, atol=1e-6)),
        metric_consistency={key: bool(np.isclose(recalculated[key], evaluation["after"][key], rtol=1e-6, atol=1e-6))
                            for key in ("accuracy", "qwk", "macro_recall", "macro_f1", "weighted_f1", "referable_recall", "specificity", "severe_recall", "brier", "ece")},
        primary_explanations=dict(lock_cases=lock["evaluation"]["explanations"], gradcam_cases=len(primary_ids),
                                  lime_cases=len(primary_lime_ids), correct_cases=len(correct_ids),
                                  error_cases=len(primary_ids - correct_ids),
                                  correct_case_ids=sorted(correct_ids),
                                  error_case_ids=sorted(primary_ids - correct_ids),
                                  all_primary_cases_valid=primary_ids <= (correct_ids | error_ids),
                                  interpretation="Eight lock-precommitted explanation slots select error cases; eight correct reference cases are also documented. selected_cases is zero because the image-only release has no selected-model SHAP."),
        supplementary_explanations=dict(model=supplementary["model_version"], split=supplementary["split"],
                                        cases=len(supplementary["cases"]),
                                        global_mean_absolute_shap=supplementary.get("global_mean_absolute_shap"),
                                        limitation=supplementary["limitations"]),
        error_categories=dict(Counter(category for item in errors for category in item["categories"])),
        validation_vs_heldout=dict(validation=validation["after"], heldout=evaluation["after"]),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/final/scientific-audit.json"))
    run(**vars(parser.parse_args()))
