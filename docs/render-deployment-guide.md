# Render deployment preparation

## Architecture and status

Deploy the Next.js dashboard and FastAPI service as separate services. The
frontend can use Render Free; the selected ResNet50 backend is **not verified
for Render Free**: local peak process memory was 568,836,096 bytes (about
542 MiB), above the 512 MiB limit. Use a larger service only after explicit
approval and a hosted-memory test. The Blueprint deliberately defaults the API
to the non-billable Free plan rather than selecting a paid tier automatically.
No Render service, artifact upload, billing
connection, or deployment was created by this project.

The repository intentionally excludes APTOS images, model weights, trained ZIPs,
audit SQLite, MLflow data and derived explanation images. A hosted service has
aggregate dashboard evidence only until permitted serving artifacts are supplied.
`backend/public_evidence.json` is an aggregate-only, checksum-verified export.
Generate it locally with `PYTHONPATH=. .venv/bin/python scripts/export_public_evidence.py`,
review it, and obtain distribution approval before committing it.
`backend/public_evidence.json` is an aggregate-only, checksum-verified export.
Generate it locally with `PYTHONPATH=. .venv/bin/python scripts/export_public_evidence.py`,
review it, and obtain distribution approval before committing it.
Without the verified imported bundle, `/health` is available and `/ready` returns
503; `/predict` never fabricates a result.

## Blueprint and manual configuration

`render.yaml` defines `retinalens-frontend` and `retinalens-api`. Configure:

- Frontend build: `npm ci && NEXT_PUBLIC_RETINA_API=$NEXT_PUBLIC_RETINA_API npm run build`
- Frontend start: `npm run start -- --hostname 0.0.0.0 --port $PORT`
- API build: `sh scripts/install_cpu_runtime.sh` (ordinary packages from PyPI; only CPU Torch wheels from the official PyTorch index)
- API start: `python -m uvicorn backend.main:app --host 0.0.0.0 --port $PORT --workers 1`
- API health check: `/health`
- Frontend `NEXT_PUBLIC_RETINA_API`: the exact HTTPS API URL
- API `RETINA_CORS`: the exact HTTPS frontend origin, comma-separated only if needed
- API `RETINA_HOSTED=true`: disables public image uploads and mutable audit review
  while privacy, retention, authentication, rate-limit, and durable-audit controls
  have not been approved.
- API `RETINA_HOSTED=true`: disables public image uploads and mutable audit review
  while privacy, retention, authentication, rate-limit, and durable-audit controls
  have not been approved.

Do not set CORS to `*`. Render’s ephemeral disk is unsuitable for persistent
audit history or MLflow. Do not expose MLflow, DVC, audit databases, raw images,
or restricted explanation cases publicly.

## Artifact decision gate

Serving requires the verified `artifacts/v2-release/model.pt`, selection lock,
calibration/provenance metadata and final aggregate reports. It does **not**
require the complete raw dataset for inference, but the artifact bundle must be
lawfully redistributable and delivered privately with SHA-256 verification. Do
not upload `RetinaIQ-trained.zip`, checkpoint, APTOS data, or derived retinal
images until licensing/competition terms and user approval are established.
The APTOS rules allow non-commercial/academic use but prohibit making Competition
Data available to people who have not accepted the rules; they do not establish
permission to publish images, manifests, predictions, or derivative archives.

## Optional ONNX investigation

ONNX is not a production dependency or serving switch. In an isolated environment
install `-r requirements-onnx.txt`, then run `PYTHONPATH=. python
scripts/export_verify_onnx.py`. It writes ignored outputs under `artifacts/onnx/`,
checks the graph, and compares deterministic logits using a predeclared `1e-4`
maximum absolute tolerance. It does not establish Linux/Render memory feasibility;
ordinary ONNX Runtime also cannot produce the PyTorch gradient-based Grad-CAM.
The APTOS rules allow non-commercial/academic use but prohibit making Competition
Data available to people who have not accepted the rules; they do not establish
permission to publish images, manifests, predictions, or derivative archives.

## Optional ONNX investigation

ONNX is not a production dependency or serving switch. In an isolated environment
install `-r requirements-onnx.txt`, then run `PYTHONPATH=. python
scripts/export_verify_onnx.py`. It writes ignored outputs under `artifacts/onnx/`,
checks the graph, and compares deterministic logits using a predeclared `1e-4`
maximum absolute tolerance. It does not establish Linux/Render memory feasibility;
ordinary ONNX Runtime also cannot produce the PyTorch gradient-based Grad-CAM.

For a safe public academic demonstration before that decision, host only the
aggregate dashboard and disable prediction/explanation interactions through
the explicit unavailable state. Public users must not upload identifiable health
data. CORS is not authentication; a future public inference service needs access
control, rate limiting, retention policy, and institutional review.

## Local validation and rollback

```sh
PYTHONPATH=. .venv/bin/python -m pytest -q
.venv/bin/ruff check retinaiq backend tests scripts
npm --prefix frontend run build
```

Deploy frontend first, then configure its API URL, then deploy the API. Confirm
`/health` and `/ready`; only the latter proves a verified serving bundle. Roll
back by restoring a prior approved service revision and matching verified bundle;
never substitute a checkpoint without a new release review.
