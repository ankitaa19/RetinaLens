#!/usr/bin/env python3
"""Export reviewed, aggregate-only research evidence for the public dashboard.

This deliberately does not copy manifests, images, predictions, case IDs, model
weights, or explanation payloads.  Run locally, inspect the output, then obtain
data/licensing approval before committing the resulting public files.
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metric(report):
    return {key: report[key] for key in ("count", "support", "confusion", "qwk", "accuracy",
        "recall", "precision", "f1", "macro_recall", "macro_f1", "weighted_f1",
        "referable_recall", "specificity", "severe_recall", "referable_auc", "macro_ovr_auc",
        "brier", "ece", "nll", "reliability", "confidence_histogram") if key in report}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "backend" / "public_evidence.json")
    args = parser.parse_args()
    paths = {
        "dataset": ROOT / "artifacts/integrity-v2/dataset.json",
        "evaluation": ROOT / "artifacts/final/evaluation.json",
        "audit": ROOT / "artifacts/final/scientific-audit.json",
        "candidates": ROOT / "artifacts/v2-release/candidate-comparison.json",
        "selection": ROOT / "artifacts/v2-release/selection-lock.json",
        "provenance": ROOT / "artifacts/v2-release/model-provenance.json",
    }
    source = {name: load(path) for name, path in paths.items()}
    dataset, evaluation, audit, selection = (source[key] for key in ("dataset", "evaluation", "audit", "selection"))
    candidates = []
    for item in source["candidates"]:
        config, after = item.get("config", {}), item.get("after", {})
        candidates.append({"version": item["version"], "phase": item.get("phase"), "baseline": item.get("baseline"),
            "backbone": config.get("backbone"), "multimodal": config.get("multimodal"), "enhanced": config.get("enhanced"),
            **{key: after.get(key) for key in ("qwk", "macro_recall", "ece", "referable_recall")},
            **{key: item.get(key) for key in ("parameters", "model_bytes", "cpu_median_ms", "cpu_p95_ms")}})
    payload = {
        "schema": "retinalens-public-evidence-v1",
        "distribution": {"aggregate_only": True, "contains_raw_images": False, "contains_case_identifiers": False,
                         "contains_predictions": False, "approval_required": "Review dataset/model redistribution terms before publishing."},
        "dataset": {key: dataset[key] for key in ("version", "dataset_version", "rows", "pngs", "eligible", "exclusions", "class_counts", "splits", "quarantine", "exact_pairs", "near_pairs", "groups", "phash_radius", "policy", "threshold_scan", "clinical_missing", "clinical_provenance", "patient_grouping")},
        "evaluation": {"version": evaluation["version"], "split": evaluation["split"], "before": metric(evaluation["before"]),
                       "after": metric(evaluation["after"]), "qwk_group_bootstrap_95": evaluation["qwk_group_bootstrap_95"],
                       "confidence_coverage": evaluation.get("confidence_coverage"), "operating": evaluation.get("operating")},
        "comparison": candidates,
        "selection": {key: selection[key] for key in ("version", "selection", "validation_qwk", "validation_referable_recall", "cpu_p95_ms", "cpu_p95_budget_ms", "operating_policy")},
        "error_summary": audit["error_categories"],
        "explainability": {"selected_model": audit["selected_model"], "primary_explanations": {key: audit["primary_explanations"][key] for key in ("lock_cases", "gradcam_cases", "lime_cases", "correct_cases", "error_cases", "all_primary_cases_valid", "interpretation")}, "supplementary_explanations": audit["supplementary_explanations"]},
        "provenance": {"academic_only": source["provenance"]["academic_only"], "version": source["provenance"]["version"], "limitations": source["provenance"]["limitations"], "source_digests": {name: sha(path) for name, path in paths.items()}},
        "mlops": {"historical_tracking": "local MLflow evidence; no public tracking server", "registered_models": 0,
                  "dvc_pipeline_declared": True, "ci_workflow_declared": True},
    }
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()
    text = encoded.decode()
    forbidden = ("id_code", '"sample"', "train_images", "predictions.csv", "data:image", "artifacts/")
    if any(token in text for token in forbidden):
        raise ValueError("public evidence privacy allowlist violation")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(encoded)
    args.out.with_suffix(".sha256").write_text(hashlib.sha256(encoded).hexdigest() + "  " + args.out.name + "\n")


if __name__ == "__main__":
    main()
