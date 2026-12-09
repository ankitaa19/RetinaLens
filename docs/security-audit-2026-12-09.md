# RetinaLens security and privacy audit — 2026-12-09

## Verified controls

- The API accepts bounded PNG or JPEG uploads, enforces pixel and multipart body limits, decodes locally, and closes uploaded files. It does not write upload bytes or original filenames to audit SQLite.
- Clinical inputs are range-validated. Full calibrated weights are required before prediction or explanation. Missing model artifacts return an unavailable state rather than generated probabilities.
- CORS defaults to loopback origins. Local startup scripts bind loopback interfaces. Public deployment requires authentication, TLS, access controls and institutional review.
- Candidate and final artifact ZIPs use allowlists, checksum verification, size limits, path validation and exact split, lock, checkpoint and held-out row checks. PyTorch checkpoints are loaded with `weights_only=True`.
- The final archive excludes raw retinal images, labels CSVs, secrets, caches and non-selected comparison checkpoints.
- Audit events retain only timestamps, model version, coarse clinical bins, confidence, status and latency. The action log records explanation and review actions. SQLite is append-oriented, not tamper-evident.

## Findings and limitations

- `pip-audit` reports PYSEC-2026-2447 / CVE-2025-69872 for transitive `diskcache` 5.6.3, installed through `dvc-data`; it is not called by the API or bundled in the Kaggle source package. The issue is unsafe pickle deserialization when an attacker can write to a DiskCache directory. The public package index available to this environment has no newer release (5.6.3 is latest), so an attempted compatible 5.6.4 upgrade was not available. Mitigation: keep the DVC cache local, ignored and writable only by the owner; do not run DVC against untrusted cache directories. Reassess when an upstream release is published.
- Runtime and research security scopes are audited separately. The minimal serving environment excludes DVC/DiskCache and is audited in the main CI workflow. The scheduled/manual research workflow audits DVC/MLflow tooling and deliberately reports the outstanding DiskCache finding without an ignore rule. CPU-only Torch/Torchvision wheels come from the official PyTorch index rather than PyPI; package-audit results cover vulnerability records available for installed distributions but do not constitute vendor-specific assurance for those index-hosted wheels.
- Docker CLI was unavailable on this host, so `docker compose config` and image builds were not executed. Dockerfiles and compose configuration were inspected statically.
- Dependency scanning found no obvious committed private keys, cloud access-key patterns or assignment-style secrets in source files. This is not a substitute for repository-host secret scanning.
- The project is not a healthcare deployment, clinical validation, HIPAA certification, DPDP compliance certification or medical-device approval. The governance checklist distinguishes implemented controls from obligations that need legal and institutional review.

## Clinic boundary

Retinal images, identifiers, clinical values, linked outcomes, detailed audit logs and potentially identifying derived explanation artifacts must remain inside a controlled clinic or research environment. Any aggregate export needs approved purpose, access control, disclosure-risk review and applicable dataset permission.
