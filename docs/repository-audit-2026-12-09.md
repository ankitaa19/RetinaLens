# Repository audit — 2026-12-09

## Implemented and locally verified

- Frozen v2 integrity artifacts, duplicate controls, quarantine and reproducible statistical DVC baselines.
- GPU trainer with explicit CUDA subprocess initialization, AMP, atomic checkpoints, epoch-boundary resume, finite-loss guard, disk-space guard and validation-only candidate evidence.
- Validation-only ranking, calibration, quality-review policy, release lock and explicit lock-digest confirmation before held-out evaluation.
- Secure archive allowlisting, checksums, manifest and lock matching, exact held-out row validation and post-verification local CPU inference.
- Grad-CAM, conditional SHAP, image and clinical LIME code paths. A Grad-CAM empty map is an unavailable-attention state and never an overlay. An image-only release triggers a separately identified validation-only multimodal supplementary explanation pack.
- Local-only API validation, bounded image uploads, unavailable-model behavior, audit events, action audit records, monitoring, MLflow registry gates, DVC metadata, Docker and CI definitions.
- The ten-section frontend has pending/offline states and uses API artifacts instead of invented metrics.

## Implemented but awaiting trained artifacts

- Full candidate comparison table, selected model, calibrated threshold, release lock, final evaluation chart, final error cases, trained-model attributions, MLflow candidate registration and approved-model activation.
- Held-out explainability has a precommitted count in the lock. If the selected model has clinical inputs, it produces Grad-CAM, image LIME, clinical LIME and conditional SHAP. An image-only selected model produces only image explanations for that model. Clinical attributions must be reported separately for a clearly named multimodal or clinical-only model, never attributed to the image-only selected model.

## Requires Kaggle GPU or the returned archive

- CUDA allocation and AMP verification, all nine full candidate runs, actual timings, validation ranking, calibration, selection lock, held-out evaluation, final explanations, error analysis and efficiency figures.
- The active Kaggle session must continue unchanged. This repository audit did not query, modify or interrupt it.

## Known limitations

- APTOS patient-level isolation is unverified.
- Age and HbA1c are simulated and cannot support clinical association claims.
- The API audit SQLite database is append-oriented, not tamper-evident.
- This is an academic decision-support prototype, not a diagnostic device, clinical validation study or legal compliance certification.
