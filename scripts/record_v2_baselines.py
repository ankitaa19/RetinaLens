"""Record v2 baseline validation reports and mark the v1 runs as historical."""
import json
from pathlib import Path

from retinaiq.operations import track, tracking
from retinaiq.preflight import V1_SHA, approved_policy


def main():
    new_sha = approved_policy()["manifest_sha"]
    mlflow = tracking()
    client = mlflow.MlflowClient()
    history = mlflow.get_experiment_by_name("RetinaIQ")
    if history is not None:
        for run in client.search_runs([history.experiment_id], filter_string=f"tags.split_sha = '{V1_SHA}'"):
            client.set_tag(run.info.run_id, "dataset_version", "v1")
            client.set_tag(run.info.run_id, "compatibility", "historical_incompatible_with_v2")
    active = mlflow.get_experiment_by_name("RetinaIQ-v2")
    runs = Path("artifacts/runs")
    for name in ("majority-v2", "clinical-v2"):
        folder = runs / name
        report = json.loads((folder / "validation.json").read_text())
        if report["split_sha"] != new_sha:
            raise ValueError(f"{name} must be regenerated against v2")
        existing = active and client.search_runs([active.experiment_id],
            filter_string=f"tags.split_sha = '{new_sha}' and tags.mlflow.runName = '{name}'")
        if not existing:
            track(folder, report)
            active = mlflow.get_experiment_by_name("RetinaIQ-v2")
    versions = {}
    for path in sorted(runs.glob("*/validation.json")):
        report = json.loads(path.read_text())
        versions[path.parent.name] = dict(split_sha=report["split_sha"], phase=report["phase"],
            approved_split_compatible=report["split_sha"] == new_sha,
            usable_for_screening=False, reason="statistical baseline" if report["split_sha"] == new_sha else
            "superseded v1 split")
    (Path("artifacts/integrity-v2") / "run-compatibility.json").write_text(json.dumps(versions, indent=2))
    for run in client.search_runs([active.experiment_id]):
        print(run.info.run_id, run.info.run_name, run.info.status, run.data.tags["split_sha"])


if __name__ == "__main__":
    main()
