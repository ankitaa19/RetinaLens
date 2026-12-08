"""Local MLflow tracking and registry aliases with evidence-gated approval."""
import argparse
import json
from pathlib import Path

MODEL = "RetinaIQ"


def tracking():
    import os

    import mlflow
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///artifacts/mlflow.sqlite"))
    return mlflow


def track(out, report):
    import numpy as np
    from mlflow.models import infer_signature
    mlflow = tracking()
    dataset_version = report["config"].get("dataset_version", "v1")
    mlflow.set_experiment("RetinaIQ-v2" if dataset_version == "v2" else "RetinaIQ")
    with mlflow.start_run(run_name=out.name):
        mlflow.log_params(report["config"])
        mlflow.set_tags({"phase": report["phase"], "split_sha": report["split_sha"], "dataset_version": dataset_version})
        for epoch in report["history"]:
            mlflow.log_metrics({k: v for k, v in epoch.items() if k != "epoch" and v is not None},
                               step=epoch["epoch"])
        mlflow.log_metrics({k: v for k, v in report["after"].items() if isinstance(v, (int, float))})
        mlflow.log_artifact(str(out / "validation.json"))
        if report["baseline"]:
            mlflow.log_artifact(str(out / "baseline.json"))
            return
        size = report["config"]["size"]
        inputs = {"image": np.zeros((1, 3, size, size), dtype=np.float32),
                  "clinical": np.zeros((1, 2), dtype=np.float32)}
        signature = infer_signature(inputs, np.zeros((1, 5), dtype=np.float32))
        mlflow.log_artifact(str(out / "model.pt"), "checkpoint")
        mlflow.log_dict(signature.to_dict(), "checkpoint/signature.json")
        if report["phase"] == "validation":
            from retinaiq.mlflow_model import TensorModel
            model = mlflow.pyfunc.log_model(
                name="retinaiq_tensor", python_model=TensorModel(), signature=signature,
                artifacts={"checkpoint": str((out / "model.pt").resolve())},
                code_paths=["retinaiq"], pip_requirements="requirements.txt",
            )
            version = mlflow.register_model(model.model_uri, MODEL)
            client = mlflow.MlflowClient()
            client.set_model_version_tag(MODEL, version.version, "candidate_path", str(out.resolve()))
            client.set_registered_model_alias(MODEL, "candidate", version.version)


def approve(version, evaluation, reviewer):
    from retinaiq.study import digest
    mlflow = tracking()
    client = mlflow.MlflowClient()
    item = client.get_model_version(MODEL, version)
    path = Path(item.tags["candidate_path"])
    validation = json.loads((path / "validation.json").read_text())
    evidence = json.loads(Path(evaluation).read_text())
    if (validation["phase"] != "validation" or evidence["split"] != "test"
            or evidence["version"] != validation["version"] or evidence["split_sha"] != validation["split_sha"]
            or evidence["checkpoint_sha"] != digest(path / "model.pt") or not reviewer.strip()):
        raise ValueError("Approval requires matching held-out evidence and a named academic reviewer")
    client.set_model_version_tag(MODEL, version, "academic_reviewer", reviewer)
    client.set_model_version_tag(MODEL, version, "evaluation_sha256", digest(Path(evaluation)))
    client.set_registered_model_alias(MODEL, "approved", version)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("version")
    parser.add_argument("evaluation")
    parser.add_argument("--reviewer", required=True)
    arguments = parser.parse_args()
    approve(arguments.version, arguments.evaluation, arguments.reviewer)
