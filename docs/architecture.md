# Architecture

```mermaid
flowchart LR
  Raw[Read-only APTOS dataset] --> Audit[Checksums and image audit]
  Audit --> Split[Grouped split manifest]
  Split --> Train[Baselines and CNN experiments]
  Train --> Validate[Validation calibration and selection]
  Validate --> Hold[Held-out evaluation]
  Hold --> Review[Academic evidence review]
  Review --> API[Local FastAPI inference]
  Artifacts[Audit and evaluation artifacts] --> API
  API --> UI[Next.js dashboard]
  API --> SQL[SQLite audit]
```

`retinaiq/images.py` provides deterministic preprocessing for training, inference and explanations. `study.py` constructs versioned manifests with clinical provenance. `models.py` defines streaming data loading, model heads and scaling. `train.py`, `metrics.py`, `select.py` and `evaluate.py` cover experimentation and immutable first evaluation output per directory. `explain.py` provides model-conditioned attribution. `operations.py` records MLflow runs and aliases. `backend/main.py` reads actual artifacts and serves local requests. Browser state retains selected files during a session and releases preview URLs when inputs change. SQLite tracks request metadata rather than raw uploads.
