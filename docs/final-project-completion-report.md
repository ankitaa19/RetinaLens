# RetinaLens final project completion report

**Audit date:** 2026-12-09
**Verdict:** **PASS WITH LIMITATIONS** — local integration, evidence reporting,
and repository safeguards passed the checks below. This is not a clinically
validated or approved diagnostic system.

## Runtime repair and acceptance audit update

Manual acceptance initially reached an unrelated Breast Cancer service on port
8000 (`app.main:app`, different working directory), explaining its `/health`
404 and missing dashboard data. It was not terminated. `scripts/start-local.sh`
now identifies occupied ports, refuses to stop other applications, waits for
model readiness, starts the frontend with the matching API address and cleans
up only its own child processes. `scripts/stop-local.sh` uses launcher-recorded
PIDs only. A safe alternate-port launch (`RETINA_PORT=8015
RETINA_WEB_PORT=3015`) was verified.

That launch exposed an actual CORS defect: alternate frontend ports were not
allowed. CORS is now restricted to loopback hostnames at any port, not widened
to a wildcard. The dashboard times out stuck requests after ten seconds with an
offline explanation; sidebar state now updates on click and remains correct for
direct hashes, refresh, back and forward. Its sample picker now uses only
validation images, preventing accidental held-out inference.

## Scientific evidence and integrity

The selected locked candidate is `resnet-baseline`. The trained ZIP SHA-256 is
`b7100aeebcf986451a85ed791df7a56f15fbf1e72880f102bca318f6a21d81d3`; it passed
structural verification and its embedded checksum manifest contains 94 files.
The checkpoint SHA-256
`6cda67f096265e606f7b430d40ebb684d66413da53b859f3f365a415034a6937` matches
the selection lock and evaluation provenance. The lock SHA-256 is
`16cafd962c70d6387ef3e11197feec68fdd871358f91e42976daaa8562e6f24c`.

Offline recalculation from saved 513-row predictions agreed with locked evidence:
accuracy 0.8441, QWK 0.9072 (95% CI [0.8751, 0.9357]), macro recall 0.7294,
macro F1 0.7243, weighted F1 0.8449, referable recall 0.9128, specificity
0.9763, Brier 0.2435 and ECE 0.0511. Grade-3 recall is 0.6892 and grade-4
recall 0.5000. No held-out inference was rerun during this audit.

## Explanations, backend and frontend

`selected_cases: 0` correctly means zero selected-model SHAP cases, since the
selected model is image-only. The primary pack has eight error and eight correct
held-out reference cases with Grad-CAM and image LIME. A distinct multimodal
candidate has eight supplementary validation cases with clinical LIME/SHAP on
simulated features. The original evidence was preserved; the provenance layer
is `artifacts/final/scientific-audit.json` and `/explanations/supplementary`.
Empty Grad-CAM maps are explicitly unavailable without an overlay; non-finite
states are rejected.

All ten RetinaLens sections are implemented and navigation-tested: Overview,
Patient Screening, Explainability, Feature Engineering, Model Comparison,
Evaluation Dashboard, Error Analysis, MLOps Pipeline, Governance and
Compliance, and Audit Logs. The backend provides health/readiness, model,
quality, prediction, explanation, evidence, monitoring and privacy-minimized
audit endpoints. A non-held-out PNG produced real imported-model inference:
five calibrated probabilities summing to 1.000000066 (float precision),
image-only status, Grad-CAM/LIME availability and a review recommendation. A
text upload returned HTTP 415 and the request wrote an audit event without image
storage.

The controlled Apple M2 forward-pass benchmark (batch one, 224px, two threads,
20 warm-ups, 100 timed calls) measured median 24.98 ms, P95 27.27 ms and P99
34.95 ms. It excludes decoding, preprocessing and HTTP timing; it does not
replace the original import benchmark with its higher P95.

## Verification results

| Command | Result |
| --- | --- |
| `PYTHONPATH=. .venv/bin/python -m pytest -q` | 33 passed, no skips, 3 third-party warnings |
| `.venv/bin/ruff check retinaiq backend tests scripts` | passed |
| `npm --prefix frontend run typecheck` | passed |
| `npm --prefix frontend run build` | passed |
| `cd frontend && npm test` | 5 Playwright tests passed |
| ZIP SHA, structure and embedded manifest inspection | passed |
| Local readiness/prediction/upload smoke check | passed |

Chromium was installed locally only because Playwright lacked its executable.
The five browser tests cover every sidebar section, direct hash load, refresh,
back/forward history, unavailable-model quality flow, mobile layout, and a
fixture-only explanation rendering contract. Separate real-browser acceptance
against the imported model verified all ten sections, actual evidence, a
validation-image prediction, Grad-CAM and an audit event; screenshots remain
in ignored local artifacts. No frontend lint script is configured. The source archive
`artifacts/kaggle/RetinaIQ-Kaggle-Final-v4.zip` was created without replacing
older archives and verifies as
`355adb30eb5e27512ac2da76d68ac2f14555451358fdb25a30bb0ad9087ad2ec`.

## Final dashboard and MLOps refinement

The generic dashboard formatter was replaced for normal views: metric names,
proportions, model sizes, latency and unavailable values are rendered for people
rather than as serialized API objects. Original count (3,662), eligible count
(3,583) and 79 quarantined images are explicit. The validation-only picker,
image-only clinical-input notice, referral wording and new-screening reset avoid
stale or misleading screening presentation. The information-exposure audit is
at `docs/frontend-backend-information-audit.md`.

Eleven saved v2 validation reports were imported into the local MLflow experiment
`RetinaIQ-v2 retrospective evidence` with an evidence-path tag and imported
metrics/parameters. The import is idempotent (second run: zero new records),
does not alter training timestamps or histories, and creates no registered model.
The pre-existing store contains 17 total runs across local experiments and zero
registered models; the release lock remains the authoritative academic approval
record. `dvc status` was inspected without `dvc repro`; it reports modified
`data/raw` and `retinaiq/metrics.py` dependencies for three configured stages.

## MLOps, privacy and academic files

The frozen v2 dataset retains 2,561/509/513 train/validation/test records after
duplicate-conflict quarantine. Splits, checkpoint, lock, calibration and
thresholds were not changed. DVC reports raw-data and metric-code dependency
changes; no `dvc repro` was run. MLflow-compatible files are local evidence, not
proof of production promotion.

`.gitignore` protects raw data, artifacts, ZIPs, weights, environment files,
keys, audit SQLite logs and build caches. No tracked raw images, ZIPs, weights,
PEM/key or `.env` files were found. Uploads enforce type, size and safe decode.
The security audit documents unresolved `diskcache 5.6.3` advisory
PYSEC-2026-2447 / CVE-2025-69872. It is transitive through `dvc-data`, uses a
local owner-only ignored cache, and no newer package was available from the
configured index; `pip-audit` therefore remains the one known finding. Docker
build execution remains unverified because Docker was not locally available.

The 1,529-word academic report is `docs/integrated-academic-report.md`.
Supporting deliverables are `architecture.md`, `dataset-report.md`,
`feature-engineering-report.md`, `model-comparison-report.md`,
`evaluation-report.md`, `explanation-pack.md`, `error-analysis-report.md`,
`model-card.md`, `compliance-checklist.md`, `security-audit-2026-12-09.md`,
`mlops-guide.md`, `academic-traceability-matrix.md`, `viva-guide.md` (40 Q&As),
and `local-final-integration.md`.

## Limitations and launch

Patient-level isolation is unavailable; advanced-grade underestimation and
missed referable cases require human review; APTOS-only evidence is neither
external nor prospective validation; simulated clinical values are not clinical
utility; and attributions do not prove lesions or causality. No Git commit or
push was made; the working tree remains uncommitted.

```sh
cd /Users/ankitalokhande/Desktop/RetinaIQ
PYTHONPATH=. .venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000
# second terminal
cd /Users/ankitalokhande/Desktop/RetinaIQ/frontend && npm run dev
```

Open `http://127.0.0.1:3000` and keep it local. Use appropriate fundus images
only; webcam photos are not validated retinal inputs.

## Deployment preparation update

Production dependencies now have a dedicated `requirements-runtime.txt`; DVC,
MLflow, test tools and research-only packages are absent from the API image.
`constraints.txt` sets corrected dependency floors for filelock and setuptools,
and GitHub Actions uses it together with `pip check`. `render.yaml` defines a
frontend plus single-worker API service, but no cloud action was taken.

Render Free backend feasibility is **not verified and likely insufficient**:
the measured local peak process memory (568,836,096 bytes) exceeds 512 MiB.
The source repository deliberately contains no model/data serving bundle, so a
hosted API will report model unavailable until lawful private artifact delivery
and a larger-memory hosting decision are approved. See
`docs/render-deployment-guide.md`.

## CI dependency-resolution correction

The original backend CI passed `--index-url https://download.pytorch.org/whl/cpu`
while resolving every dependency, causing secure `filelock` resolution to fail.
`scripts/install_cpu_runtime.sh` now installs ordinary runtime dependencies and
security floors from PyPI, then installs only `torch==2.15.0` and
`torchvision==0.29.2` from the official CPU wheel index with `--no-deps`, then
runs `pip check`. An isolated Python 3.12 environment verified filelock 4.4.1,
setuptools 84.2.1, CPU Torch/Torchvision imports, `torch.cuda.is_available()==False`,
and a clean runtime `pip-audit`. Linux CPython 3.12 wheel download verification
also found the official `manylinux_2_28_x86_64` CPU wheels; no Linux container
execution was available.

Main CI now has a clean `runtime-security` job and a full research/test `backend`
job. A separate scheduled/manual research audit intentionally surfaces (rather
than suppresses) the unresolved transitive DiskCache finding. Remote GitHub
Actions has not yet run this correction, so its success is not claimed.

## CI versus private research integrity tests

The frozen-manifest/final-source-archive assertion requires ignored private
research artifacts and is marked `research_artifacts`. GitHub CI runs
`pytest -m "not research_artifacts"`; local research verification runs
`pytest -m research_artifacts` and remains strict about missing or mismatched
manifests and archives. Repository-only fixture tests continue to verify
manifest SHA-256 handling, corruption detection, ZIP member integrity and
missing-artifact handling without substituting synthetic data for scientific
verification.
