# RetinaLens academic traceability

The private GPU execution, validation-only selection, calibration, release lock and one-time held-out evaluation are complete. This matrix distinguishes those imported, checksum-verified artifacts from infrastructure that remains only locally or fixture verified.


Official CO2 and CO5 wording was unavailable. Exact mapping remains pending.

| Case Study 41 requirement | Implementation evidence | Status |
| --- | --- | --- |
| Preprocessing and feature engineering | Dataset integrity and feature engineering reports, v2 quarantine and split manifest | Implemented and audited |
| Image and clinical fusion | Nine validation reports and candidate comparison | Implemented; simulated clinical inputs are supplementary only |
| Model evaluation and uncertainty | Locked validation/calibration/final evaluation evidence | Selected-model held-out result verified offline |
| Explainability and error analysis | Primary and supplementary explanation packs, error inventory | Implemented with provenance restrictions |
| MLOps and lifecycle | DVC pipeline, MLflow logs, review workflow, Docker and CI | Local workflows verified as detailed in completion report |
| Deployment and monitoring | FastAPI, Next.js, SQLite and monitoring API | Local implementation, clinical operation pending |
| Governance | Checklist, model card and limitations | Academic controls documented |
| CO2 and CO5 | Official outcome text and instructor confirmation | Pending |

## Expanded requirement coverage

| Requirement | Evidence path | Classification |
| --- | --- | --- |
| Retinal preprocessing and quality control | `retinaiq/images.py`, v2 integrity report and preprocessing figure | Implemented and locally verified |
| Simulated age and HbA1c, training-only scaling | `retinaiq/study.py`, `retinaiq/models.py`, provenance JSON | Implemented and locally verified. Simulated values are not clinical evidence. |
| Nine CNN candidates and transfer learning | `artifacts/v2-release/candidate-comparison.json`, candidate policy | Implemented and validation-measured. |
| Majority and clinical-only baselines | `artifacts/runs/majority-v2`, `artifacts/runs/clinical-v2` | Implemented and measured on validation only |
| Validation-only selection and calibration | `artifacts/v2-release/selection-lock.json`, `validation.json` | Selected ResNet50 Baseline locked before held-out evaluation. |
| Held-out safeguards and metrics | `artifacts/final/evaluation.json`, `predictions.csv` | Completed once; offline consistency audited. |
| Grad-CAM, SHAP and LIME | `artifacts/final`, `docs/explanation-pack.md` | Primary image-only and supplementary validation evidence verified. |
| Error analysis and review | `artifacts/final/errors.json`, `/errors` API | Completed; no feedback into model selection. |
| DVC, MLflow, lifecycle and rollback | `dvc.yaml`, `retinaiq/operations.py`, `docs/mlops-guide.md` | Infrastructure implemented. Full-model registration pending. |
| Privacy, governance and audit | `backend/main.py`, compliance checklist | Implemented controls and limitations documented. Not legal compliance evidence. |
| Clinician trust and clinic-only data | `docs/compliance-checklist.md` | Documented. External clinical validation pending. |
