# Local completion report · 8 December 2026

## Workspace and hardware

The workspace initially contained the APTOS data and Finder metadata. The source tree was created around the read-only dataset. Apple Silicon M2 environment checks reported 8 GiB RAM and 13 GiB free space before installation. The final storage check reported 10.5 GiB available. The project uses a Python 3.12 virtual environment and Node.js 22 with local dependencies and no Docker build. The system Python 3.15 was left outside the project configuration.

## Evidence available

- Dataset and EDA under `artifacts/` and `data/manifests/`. The audit found 3,662 valid images, zero exclusions, 134 exact-duplicate pairs and 8,740 candidate near pairs. Split counts are 2,626, 475 and 561. The formal [dataset report](dataset-report.md) lists every class denominator.
- Actual statistical validation and two one-epoch smoke checkpoints under `artifacts/runs/`. Results are in the [model comparison report](model-comparison-report.md).
- The preprocessing comparison uses a training image. The audit figure, manifests, smoke outputs and derived retinal visualizations remain local and are excluded from source commits.
- FastAPI and Next.js implement the dashboard workflow. The prediction gate rejects smoke checkpoints and reports missing full-model artifacts explicitly.

## Source and delivery inventory

| Location | New work |
| --- | --- |
| `retinaiq/` | Audit, image processing, split, features, PyTorch models, training, calibration, selection, holdout evaluation, attributions and MLflow |
| `backend/` | FastAPI, prediction and artifact routes, upload limits, audit and monitoring |
| `frontend/` | Next.js, TypeScript and Tailwind dashboard, lockfile and Playwright |
| `configs/` and `notebooks/` | Full/smoke configurations and Kaggle GPU notebook |
| `tests/` and `.github/workflows/` | Python fixtures, integration tests and CI |
| `dvc.yaml`, `params.yaml`, `.dvc/` | Data dependencies, reproducible stages and metrics |
| `Dockerfile`, `compose.yaml`, `scripts/` | Local and container startup plus candidate runner |
| `README.md` and `docs/` | Startup, design, governance, traceability, research reports and viva |

## Verification

- DVC reproduced the audit, clinical baseline and image-only smoke stages. A subsequent status check reported the pipeline and data up to date. The manifest was confirmed to isolate exact hashes and identified groups.
- Local MLflow contains four finished runs, covering two statistical baselines and two smoke CNNs. A temporary fixture registry verified the candidate alias, model signature and evidence-gated approval. The working registry has no approved checkpoint.
- Thirteen Pytest checks and four Playwright checks passed. Ruff, frontend production build and TypeScript checks passed. A live browser run read the real audit and completed quality assessment on one local APTOS image.
- The four offline smoke explanations are stored separately in `artifacts/smoke-explanations/`. They are labeled with the smoke phase and stay local.
- npm audit reported zero vulnerabilities. Python advisory output identifies `PYSEC-2026-2447` in the DVC-only `diskcache` dependency, without a listed fixed release. The security gate will report that finding.

## Implemented and awaiting full experiments

The comparison includes MobileNetV3-Small, EfficientNet-B0 and ResNet50, image-only and clinical fusion configurations, and majority and logistic baselines. The GPU matrix, validation-conditioned selection and held-out evaluator are supplied. Full CNN training, ordinal ablation, selected deployment model, held-out evidence and final clinical-quality attributions remain pending. Local and offline smoke results cannot establish screening performance.

## Remaining scope

External prospective validation, patient-level split verification, clinical OOD detection, authenticated review and protected retention remain outside the local prototype's demonstrated controls. Formal CO2 and CO5 mapping awaits official wording. Registry approval and rollback against a real selected model require held-out evidence and a named academic reviewer. Docker and hosted CI were not executed locally. Follow the exact [Kaggle instructions](deployment-guide.md) to resume the experimental workflow.
