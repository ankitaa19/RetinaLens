"""Idempotently import saved validation evidence into local MLflow.

This records provenance of already-completed experiments; it never trains,
evaluates, registers a model, or invents original execution timestamps.
"""
import json
from pathlib import Path

from retinaiq.operations import tracking


def main():
    mlflow = tracking()
    mlflow.set_experiment("RetinaIQ-v2 retrospective evidence")
    client = mlflow.MlflowClient()
    existing = {
        run.data.tags.get("retinalens.evidence_path")
        for experiment in client.search_experiments()
        for run in client.search_runs([experiment.experiment_id])
    }
    imported = []
    for path in sorted(Path("artifacts/runs").glob("*/validation.json")):
        relative = path.as_posix()
        report = json.loads(path.read_text())
        if report.get("config", {}).get("dataset_version") != "v2" or relative in existing:
            continue
        with mlflow.start_run(run_name=f"retrospective-{report['version']}"):
            mlflow.set_tags({"retinalens.evidence_path": relative,
                             "retinalens.import_kind": "retrospective_saved_validation_evidence",
                             "retinalens.phase": report.get("phase", "validation"),
                             "retinalens.split_sha": report.get("split_sha", "")})
            mlflow.log_params({k: str(v) for k, v in report.get("config", {}).items()})
            metrics = {k: float(v) for k, v in report.get("after", {}).items()
                       if isinstance(v, (int, float))}
            if report.get("seconds") is not None:
                metrics["recorded_seconds"] = float(report["seconds"])
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(path), "evidence")
        imported.append(report["version"])
    print(json.dumps({"imported": imported, "count": len(imported)}))


if __name__ == "__main__":
    main()
