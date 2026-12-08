# Governance and compliance

## Implemented for the academic prototype

- Purpose is retrospective academic screening research using APTOS and simulated clinical fields.
- Local inference and explanations process uploads on the configured API host. Request audit records store timestamps, version, status, confidence, latency and coarse clinical bins. A separate append-oriented action log records explanation generation and review updates with anonymous request IDs. Uploaded image bytes, original filenames and full clinical values are omitted from the audit database. The SQLite audit log is not tamper-evident and depends on host access controls.
- File and pixel limits, format checking and review flags are implemented. The service reports explicit unavailability when full calibrated weights are absent.
- The claims and results displayed in the dashboard derive from local artifacts. Audit monitoring uses local events, with no outcome-linked performance estimates.
- The academic registry review checks held-out evidence against checkpoint and split fingerprints. Reviewers manually authorize the served checkpoint.
- Dataset images, local artifacts, clinical bins and audit records are excluded from standard source commits. Confirm competition terms before using or sharing derived outputs.

## Controls required before wider use

- Record intended purpose, lawful basis or consent, roles, retention periods and contact procedures. Require named access, least privilege, authentication and independent review of export permissions.
- Use encrypted storage, managed key access, TLS within the deployment boundary, backup recovery tests and protected audit retention. The current local SQLite database requires host controls. Define and test deletion and incident response duties.
- Establish human review for failed or abstained exams and a process to report near misses. Maintain approved-version inventories, test rollback and require change review for preprocessing, thresholds or models.
- Evaluate referral sensitivity, calibration, subgroup performance and image quality by site and camera in external, prospective, clinician-reviewed data. Confirm ground truth and escalation responsibilities before use.

## Applicability to verify

- In India, evaluate the DPDP Act, phased commencement and the 2025 Rules against the intended processing, including purpose, notices, data safeguards, retention, breach notification and transfers. Confirm applicable provisions with the institution.
[Digital Personal Data Protection Act](https://www.indiacode.nic.in/indiacode/handle/123456789/22037?view_type=browse)
[MeitY rules and enforcement timeline](https://www.meity.gov.in/documents/act-and-policies/digital-personal-data-protection-rules-2025-gDOxUjMtQWa)
- For ABDM participation, assess Health Data Management Policy duties and integration agreements.
[National Health Authority policy](https://abdm.gov.in/publications/policies_regulations/health_data_management_policy)
- Before use with a medical purpose in India, verify software classification, clinical evidence and licensing obligations with institutional regulatory staff.
[CDSCO guidance on medical device software](https://www.cdsco.gov.in/opencms/export/sites/CDSCO_WEB/Pdf-documents/Guidance-document-on-Medical-Device-Software-under-MDR-2017.pdf)
- Assess HIPAA for applicable US covered entities and business associates. Assess GDPR territorial scope, lawful basis, health-data processing conditions and transfer safeguards where applicable.
[HHS covered entities and business associates](https://www.hhs.gov/hipaa/for-professionals/covered-entities/index.html)
[EU General Data Protection Regulation](https://eur-lex.europa.eu/eli/reg/2016/679/oj)
[APTOS competition rules](https://www.kaggle.com/competitions/aptos2019-blindness-detection/rules)

## What must a clinician see to trust a score?

Show the original exam, quality and abstention status, model version, predicted grade and calibrated probability distribution. Show where the model was validated, referral sensitivity with denominators and confidence intervals, relevant population limits, and who is responsible for confirming the result. Provide optional attributions with their method and target class clearly marked. For this prototype the lack of independent clinical validation and the synthetic provenance of clinical inputs are material limitations. The CDSCO software guidance provides the intended-use and clinical evaluation context.

## What data must stay inside the clinic?

Under the proposed local-only deployment boundary, keep identifiable fundus images, identifying metadata or re-identification keys, patient-linked clinical features and outcomes, linked heatmaps, and detailed logs on controlled clinic systems. Any transfer requires institution-approved purpose and access controls, applicable legal review and dataset permission. Aggregate indicators with reviewed disclosure risk can be evaluated for controlled release. This project boundary is an operational control.
