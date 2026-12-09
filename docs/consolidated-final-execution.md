# Consolidated final Kaggle execution

## Current audit

The frozen v2 manifest, duplicate groups, quarantine, candidate list, selection policy and held-out restriction are already implemented and must not change. The repository has a streaming transfer-learning trainer with recovery, AMP, CUDA subprocess initialization, validation-only candidate reports, calibration and an evidence-bound release lock. It also has secure artifact import, DVC baseline stages, MLflow-compatible reports and registry gates, local-only FastAPI upload validation, privacy-minimized audit logs, monitoring, a ten-section frontend, Grad-CAM, conditional clinical SHAP and image or clinical LIME.

Those capabilities are code and fixture-verified infrastructure. They are not evidence that any full CNN candidate, selected checkpoint, attribution, final metric, registry promotion or production monitoring has occurred. Full candidate validation, selection, calibrated release, held-out evaluation, trained-model explanations and final error analysis require the running Kaggle artifacts.

## Stage A — local validation-only release review

After the running Kaggle job has produced a complete `RetinaIQ-v2-session.zip`, download it. It must contain all nine `artifacts/runs/*` directories, each with `model.pt`, `validation.json` and `validation-logits.npz`. Do not use it for held-out evaluation.

Extract it to an empty temporary directory, then generate a release lock locally. This uses only checkpoint files and frozen validation logits, not raw images or held-out rows.

```sh
cd /Users/ankitalokhande/Desktop/RetinaIQ
mkdir -p /tmp/retinaiq-candidates
unzip /path/to/RetinaIQ-v2-session.zip -d /tmp/retinaiq-candidates
PYTHONPATH=. .venv/bin/python -m retinaiq.kaggle_release \
  --runs /tmp/retinaiq-candidates/artifacts/runs \
  --out artifacts/v2-release \
  --manifest data/manifests-v2/splits.csv \
  --explanations 8
PYTHONPATH=. .venv/bin/python -m retinaiq.release_review \
  --release artifacts/v2-release \
  --out artifacts/kaggle/RetinaIQ-release-review.zip
shasum -a 256 artifacts/v2-release/selection-lock.json
```

Review `artifacts/v2-release/selection-lock.json`, `validation.json`, `candidate-comparison.json` and the listed checkpoint digest. The policy is fixed. Review may approve the selected candidate and the precommitted eight held-out explanation cases, but may not tune thresholds, candidates, preprocessing or evaluation settings.

This stage cannot be safely combined with held-out evaluation because the lock does not exist until the nine candidate artifacts have been checked. It is validation-only and may be performed locally. Explicit human approval of the printed lock SHA-256 remains necessary.

## Stage B — one final Kaggle execution

Upload the following two archives as separate private Kaggle Dataset inputs. Do not upload APTOS images or secrets.

- `artifacts/kaggle/RetinaIQ-Kaggle-Final-v3.zip`
- `artifacts/kaggle/RetinaIQ-release-review.zip`

Attach the private Dataset containing the completed `RetinaIQ-v2-session.zip` and the official APTOS competition input. Import `notebooks/retinaiq-kaggle-v2.ipynb`, then set:

```python
MODE = "release"
RECOVERIES = [
    "/kaggle/input/completed-candidates/RetinaIQ-v2-session.zip",
    "/kaggle/input/release-review/RetinaIQ-release-review.zip",
]
ALLOW_HELDOUT = True
CONFIRMED_LOCK_SHA256 = "<the human-reviewed SHA-256>"
FULL_FILE_VERIFICATION = True
```

Use a single T4 as configured. The second GPU remains unused by design. The notebook verifies the runtime, frozen manifest, recovery artifacts and lock. It then evaluates the selected locked checkpoint once on the held-out partition, creates the locked count of explanations and exports `/kaggle/working/RetinaIQ-trained.zip`. If the release winner is image-only, it separately selects the highest-ranked eligible multimodal candidate from validation evidence only and generates supplementary clinical SHAP and LIME evidence on validation rows. Every explanation records its model identity and split. If any integrity check fails, stop and retain the output for investigation. Do not retry evaluation against a changed lock.

## Expected final export

`RetinaIQ-trained.zip` contains the selected checkpoint, release lock, validation calibration report and predictions, candidate-comparison report, majority and clinical-only baseline evidence, and nine validation reports. It also contains held-out metrics and figure, predictions, structured error records, `explanation-summary.json`, any locked Grad-CAM, LIME and clinical SHAP JSON explanation artifacts, supplementary validation-only clinical explanations when needed, efficiency and MLflow-compatible summaries, model provenance and model-card metadata, and SHA-256 checksums. It excludes raw images, labels CSVs, cached packages, source secrets and unrelated checkpoints. The selected checkpoint is retained because it is necessary for local compatibility verification. Comparison checkpoints are deliberately excluded to keep the academic evidence archive compact and avoid unnecessary distribution of trained derivatives. Their validation reports and immutable digests remain included.

## Local work after import

Place the final ZIP in the project directory and run:

```sh
PYTHONPATH=. .venv/bin/python -m retinaiq.trained_bundle import RetinaIQ-trained.zip
```

The importer rejects unsafe ZIP paths, checksum mismatches, altered split or lock digests, wrong held-out rows and malformed probabilities. It performs a genuine local CPU inference only after validation. The API and frontend then show only imported, verified final artifacts.

## Remaining GPU-dependent evidence

Candidate metrics, selection result, calibration temperature, held-out classification metrics, ROC-AUC, reliability diagram, trained Grad-CAM, SHAP, LIME, error analysis and efficiency measurements remain pending until the final archive is verified. Patient-level isolation and real clinical deployment validation remain unavailable regardless of the training outcome.
