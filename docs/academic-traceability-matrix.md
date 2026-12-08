# Academic traceability

Phases 3 and 4 prepare reproducible GPU execution and release verification. Full v2 candidate experiments, model selection and final evaluation evidence remain pending.


Official CO2 and CO5 wording was unavailable. Exact mapping remains pending.

| Case Study 41 requirement | Implementation evidence | Status |
| --- | --- | --- |
| Preprocessing and feature engineering | Dataset integrity and feature engineering reports, v2 quarantine and split manifest | V2 integrity audited locally, preprocessing ablation pending |
| Image and clinical fusion | Models, local smoke run and clinical baseline, full candidate script | Implemented, full CNN runs pending |
| Model evaluation and uncertainty | Validation reports, calibration metrics and holdout evaluator | Baseline and smoke validation measured |
| Explainability and error analysis | Grad-CAM, SHAP and LIME code, fixture tests, error records schema | Full-model explanations pending |
| MLOps and lifecycle | DVC pipeline, MLflow logs, review workflow, Docker and CI | Local workflows verified as detailed in completion report |
| Deployment and monitoring | FastAPI, Next.js, SQLite and monitoring API | Local implementation, clinical operation pending |
| Governance | Checklist, model card and limitations | Academic controls documented |
| CO2 and CO5 | Official outcome text and instructor confirmation | Pending |
