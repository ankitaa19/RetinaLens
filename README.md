# RetinaLens

Retinal Screening Risk Platform, Case Study 41. B.Tech CSE 2023–2027, Semester VII. Feature Engineering and MLOps for Applied Data Science and Emerging Technology.

RetinaLens is the user-facing name for the RetinaIQ research package. It combines fundus images with label-independent simulated age and HbA1c for an academic screening experiment. The local dashboard exposes data quality, candidate performance, evaluation artifacts and model attribution. Clinical deployment requires independent validation, regulatory review and operational controls.

## Run locally

Use Python 3.12 and Node.js 22. Keep the existing APTOS dataset under `data/raw`. Dependency pins are in `requirements.txt`, `requirements-mlops.txt`, and `frontend/package-lock.json`.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt -r requirements-mlops.txt
npm --prefix frontend ci
scripts/api.sh
```

In another terminal, run `scripts/web.sh` and open http://127.0.0.1:3000. FastAPI documentation is at http://127.0.0.1:8000/docs. Both services bind to loopback in local startup scripts.

For the normal one-command local launch, use:

```sh
bash scripts/start-local.sh
```

The launcher checks ports before starting and will not terminate another project.
Use `Ctrl-C` in its terminal or `bash scripts/stop-local.sh` to stop only its own
recorded child processes. If another application owns port 8000 or 3000, choose
safe alternates, for example `RETINA_PORT=8015 RETINA_WEB_PORT=3015 bash scripts/start-local.sh`.

## Reproduce the v2 evidence

```sh
export PATH="$PWD/.venv/bin:$PATH"
export MPLCONFIGDIR="$PWD/artifacts/mpl" DVC_NO_ANALYTICS=true
dvc repro
python -m retinaiq.preflight --raw data/raw --full
PYTHONPATH=. python scripts/record_v2_baselines.py
```

V2 accounts for all 3,662 APTOS records. It quarantines 79 images in mixed-grade duplicate components and retains 2,561 training, 509 validation and 513 held-out images. The frozen selection process chose ResNet50 Baseline and the one-time locked held-out evaluation is complete; see the [final evaluation report](docs/evaluation-report.md). The v1 split and smoke runs remain historical and incompatible with v2. Do not run `dvc repro` against a private imported release unless you intentionally want to regenerate only locally permitted pipeline artifacts. [Dataset integrity audit](docs/dataset-integrity-v2.md)

## Full experiments

The completed private run is represented by the imported trained bundle, selection lock and evaluation evidence. Obtain `RetinaIQ-trained.zip` privately and verify its SHA-256 before importing it; do not add it, raw APTOS images, or model weights to Git. The repository does not distribute those restricted artifacts. [Local final integration](docs/local-final-integration.md) and [final scientific audit](docs/final-scientific-audit.md) describe the verification boundary.

## Local MLOps evidence

Saved v2 validation reports can be represented in the local MLflow store without
training or evaluating again. The import is idempotent and labels each record as
retrospective evidence:

```sh
PYTHONPATH=. .venv/bin/python scripts/import_mlflow_evidence.py
PYTHONPATH=. .venv/bin/mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.sqlite --host 127.0.0.1 --port 5001
```

This does not register or promote a model; the immutable release lock remains
the academic approval record.

Open the [v2 Kaggle notebook](notebooks/retinaiq-kaggle-v2.ipynb) for the full training workflow. [Model comparison](docs/model-comparison-report.md) records the candidate matrix and selection rule. [MLOps guide](docs/mlops-guide.md) covers DVC, MLflow, academic approval and rollback.

## Tests

```sh
.venv/bin/ruff check retinaiq backend tests
.venv/bin/python -m pytest -q
npm --prefix frontend run build
npm --prefix frontend run typecheck
cd frontend
npx playwright install chromium
npm test
```

[Integrated report](docs/integrated-academic-report.md) · [Evaluation](docs/evaluation-report.md) · [Model comparison](docs/model-comparison-report.md) · [Governance](docs/compliance-checklist.md) · [Security audit](docs/security-audit-2026-12-09.md) · [Academic traceability](docs/academic-traceability-matrix.md) · [Local final integration](docs/local-final-integration.md) · [Final scientific audit](docs/final-scientific-audit.md) · [Viva guide](docs/viva-guide.md)

## Hosted deployment preparation

Render configuration is prepared in `render.yaml`; it does not deploy the app or
upload restricted artifacts. Read [the Render deployment guide](docs/render-deployment-guide.md)
before connecting a repository. The selected model exceeded Render Free's 512 MiB
memory tier in local measurement, so backend deployment remains conditional.
