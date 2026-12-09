# Frontend–backend information audit

Audit date: 2026-12-09. The backend remains the source of inference,
calibration, scientific metrics, artifact verification and audit persistence;
the frontend only formats allowlisted responses for display.

| Section / source | Previous presentation | Classification | Updated presentation and rationale | Verification |
| --- | --- | --- | --- | --- |
| Overview `/dataset`, `/model`, `/evaluation` | Technical keys and ambiguous counts | Main UI | Original (3,662), eligible (3,583) and quarantined (79) counts are explained; model state and named metrics are formatted | Real-browser evidence view passed |
| Screening `/predict`, `/quality` | Internal priority enum and raw quality values | Main UI + advanced details | Referral/review text is translated; selected model is explicitly image-only; technical values remain labelled | Real validation-image workflow passed |
| Explainability live and saved artifacts | Raw SHAP object and method payload fields | Main UI + advanced details | Images, method, target and limitation lead; attribution magnitudes use scientific display precision; primary and supplementary evidence remain separate | Grad-CAM browser check passed |
| Feature engineering `/dataset` | Missing-value and correlation objects serialized | Main UI + advanced details | Object payloads are no longer JSON-stringified; labelled audit/preprocessing evidence is retained | API and browser view passed |
| Model comparison `/comparison` | Raw booleans, bytes and internal metric labels | Main UI + advanced details | Bytes, latency, percent metrics and names are formatted; all eleven validation records remain backend-derived | API returned 11 records |
| Evaluation `/evaluation` | Metric keys and numeric arrays shown directly | Main UI + advanced details | Named metrics use percentages; full arrays remain only in saved scientific artifacts/charts | Offline evidence consistency passed |
| Error analysis `/errors` | Internal categories and long identifiers | Main UI + advanced details | Existing category filtering and explanation links remain; IDs are limited to case references | Locked evidence preserved |
| MLOps `/experiments`, `/registry`, `/monitoring` | Raw nested monitoring objects | Advanced details | Runtime values are formatted; MLflow-compatible records are not described as promotion evidence | Local store and endpoint inspected |
| Governance `/governance` | Markdown source rendered directly | Main UI | Structured checklist text, privacy and research limits remain; no secrets exposed | Endpoint inspected |
| Audit `/audit`, `/audit/actions` | UUIDs and metadata object values | Main UI + backend-only boundary | Privacy-minimized event rows are retained; images, filenames, payloads and stack traces are absent | Review/action persistence tested |

## Backend-only boundary

Raw model weights, filesystem paths, environment values, tensors, uploaded bytes,
original filenames, secrets and exception traces are not exposed by ordinary
dashboard endpoints. Checkpoints are not served as dashboard files. The local
application has no authentication, so a wider deployment would still require
network access control, TLS and institutional governance.

## Scientific transparency

Full precision remains in immutable artifacts and advanced research records.
The dashboard rounds only display values, uses percentages for proportion
metrics, formats model size and latency with units, and does not turn missing
values into zero. Supplementary clinical SHAP is explicitly validation-only,
simulated-feature evidence from a different multimodal candidate.
