# RetinaLens local final integration

Run these steps only after the approved final Kaggle output `RetinaIQ-trained.zip` has been downloaded. They do not retrain models or recreate held-out predictions.

## 1. Verify and import

```sh
cd /Users/ankitalokhande/Desktop/RetinaIQ
unzip -t "$HOME/Downloads/RetinaIQ-trained.zip"
PYTHONPATH=. .venv/bin/python -m retinaiq.trained_bundle import "$HOME/Downloads/RetinaIQ-trained.zip"
```

The importer checks the archive allowlist, checksums, v2 split digest, release lock, checkpoint digest, exact held-out rows and probabilities before publishing artifacts. It then performs one local CPU inference and writes `artifacts/v2-release/local-cpu-verification.json`. A failed import leaves existing artifacts intact.

## 2. Activate only after academic review

The API only auto-serves the imported default model when its checkpoint, selection lock and held-out evidence all match. Review `artifacts/selection.json`, `artifacts/v2-release/model-provenance.json` and `artifacts/final/evaluation.json` before starting it. An authorized reviewer may explicitly set the same verified local model path:

```sh
export RETINA_MODEL="$PWD/artifacts/v2-release/model.pt"
scripts/api.sh
```

In another terminal:

```sh
cd /Users/ankitalokhande/Desktop/RetinaIQ
scripts/web.sh
```

Open `http://127.0.0.1:3000`. Confirm all ten sections show verified artifacts, not pending placeholders. The service binds locally by default. Do not expose it to a public network without appropriate institutional controls.

## 3. Optional registry step

MLflow promotion requires a named academic reviewer and matching held-out evidence. Do not register smoke or baseline outputs as approved models.

```sh
PYTHONPATH=. .venv/bin/python -m retinaiq.operations <MLFLOW_VERSION> artifacts/final/evaluation.json --reviewer "Authorized reviewer"
```

## 4. Final local checks

```sh
PYTHONPATH=. .venv/bin/python -m pytest -q
PYTHONPATH=. .venv/bin/ruff check retinaiq backend tests scripts
npm --prefix frontend run typecheck
npm --prefix frontend run build
```

Record any later model replacement, rollback or governance decision through the release process. The SQLite audit log is append-oriented and not tamper-evident.
