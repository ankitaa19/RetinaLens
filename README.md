# RetinaIQ

Retinal Screening Risk Platform, Case Study 41. B.Tech CSE 2023–2027, Semester VII. Feature Engineering and MLOps for Applied Data Science and Emerging Technology.

RetinaIQ combines fundus images with label-independent simulated age and HbA1c for an academic screening experiment. The local dashboard exposes data quality, candidate performance, evaluation artifacts and model attribution. Clinical deployment requires independent validation, regulatory review and operational controls.

## Run locally

Use Python 3.12 and Node.js 22. Keep the existing APTOS dataset under `data/raw`. Dependency pins are in `requirements.txt`, `requirements-mlops.txt`, and `frontend/package-lock.json`.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt -r requirements-mlops.txt
npm --prefix frontend ci
scripts/api.sh
```

In another terminal, run `scripts/web.sh` and open http://127.0.0.1:3000. FastAPI documentation is at http://127.0.0.1:8000/docs. Both services bind to loopback in local startup scripts.

## Reproduce the v2 evidence

```sh
export PATH="$PWD/.venv/bin:$PATH"
export MPLCONFIGDIR="$PWD/artifacts/mpl" DVC_NO_ANALYTICS=true
dvc repro
python -m retinaiq.preflight --raw data/raw --full
PYTHONPATH=. python scripts/record_v2_baselines.py
```

V2 accounts for all 3,662 APTOS records. It quarantines 79 images in mixed-grade duplicate components and retains 2,561 training, 509 validation and 513 held-out images. Both statistical baselines have v2 validation reports. The v1 split, smoke runs and smoke explanations remain historical and incompatible with v2. Full CNN training and the held-out v2 evaluation are pending. [Dataset integrity audit](docs/dataset-integrity-v2.md)

## Full experiments

Phase 2.1 uses the approved v2 split and a private Kaggle source archive. Follow the [Phases 3–4 Kaggle handoff](docs/phase3-4-execution.md) and the [dataset integrity audit](docs/dataset-integrity-v2.md).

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

[Integrated report](docs/integrated-academic-report.md) · [Governance](docs/compliance-checklist.md) · [Academic traceability](docs/academic-traceability-matrix.md) · [Viva guide](docs/viva-guide.md)
