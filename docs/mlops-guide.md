# MLOps guide

Run from the repository root with project-local tools on PATH. The active DVC pipeline builds the approved v2 split, evidence visuals and statistical baselines. Historical v1 DVC metadata lives in `artifacts/integrity-v2/dvc-v1.*`. V2 baseline runs are recorded under `RetinaIQ-v2` through `PYTHONPATH=. python scripts/record_v2_baselines.py`.

```sh
export PATH="$PWD/.venv/bin:$PATH"
export DVC_NO_ANALYTICS=true MPLCONFIGDIR="$PWD/artifacts/mpl"
dvc status
dvc repro
dvc metrics show
```

DVC fingerprints the existing data dependency and records audit parameters, pipeline dependencies and output metrics. Raw APTOS data is also covered by the SHA-256 manifest. Raw images remain an external read-only dependency and have no configured DVC remote. Stage outputs use uncached tracking to protect available disk space. Reproduce on another authorized machine with the same local raw tree and compare the fingerprint.

Add `--mlflow` to training. The default SQLite URI is `sqlite:///artifacts/mlflow.sqlite`. MLflow records parameters, metrics, checkpoint artifacts and a signature describing separate normalized image and scaled clinical tensors with five probability outputs. The registry registers a Python flavor for full checkpoints and assigns a candidate alias. The local FastAPI service loads the native checkpoint for upload preprocessing and attribution. Baselines and smoke runs remain experiment records.

After review, use `python -m retinaiq.operations VERSION artifacts/final/evaluation.json --reviewer 'Reviewer name'`. Record the prior approved version and checkpoint digest. Verify the checkpoint against the registry and evaluation, then set `RETINA_MODEL` to the trusted local checkpoint and restart the API. For rollback, restore the prior approved alias through the MLflow client, restore the associated checkpoint path, restart, and verify `/model` and the audit version. The alias alone leaves runtime configuration unchanged. Restrict registry and file access to the lab operator.

CI uses fixtures and does not require APTOS. Runtime monitoring summarizes request errors, review, confidence, p95 latency and coarse clinical distributions. PSI uses the training simulation as a reference and cannot establish clinical drift. Outcome-linked performance monitoring is pending validated outcome data.
