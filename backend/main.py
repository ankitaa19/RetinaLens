"""Local-only FastAPI interfaces for screening research and study artifacts."""
import json
import os
import pickle
import re
import sqlite3
import time
import uuid
import hashlib
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image
from pydantic import BaseModel, Field, ValidationError
from scipy.special import rel_entr

from retinaiq.explain import explain, predictor
from retinaiq.images import MAX_BYTES, prepare, quality, upload
from retinaiq.models import load_model
from retinaiq.study import digest

app = FastAPI(title="RetinaLens", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=os.getenv(
    "RETINA_CORS", "http://localhost:3000,http://127.0.0.1:3000").split(","),
    # Local development may use a different free frontend port. This is
    # deliberately limited to loopback hostnames, not a wildcard origin.
    allow_origin_regex=os.getenv("RETINA_CORS_REGEX", r"https?://(localhost|127\.0\.0\.1)(:\d+)?"),
    allow_methods=["GET", "POST"], allow_headers=["Content-Type"])

class UploadLimit:
    """Bound the entire multipart body before request parsing."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        if (scope["type"] != "http" or scope["method"] != "POST"
                or not (path in {"/predict", "/quality"} or path.startswith("/explain/"))):
            await self.app(scope, receive, send)
            return
        limit = MAX_BYTES + 65_536
        response = JSONResponse({"detail": "Upload exceeds 12 MiB"}, status_code=413)
        declared = dict(scope["headers"]).get(b"content-length", b"")
        if declared and (not declared.isdigit() or int(declared) > limit):
            await response(scope, receive, send)
            return
        chunks, size = [], 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            size += len(chunk)
            if size > limit:
                await response(scope, receive, send)
                return
            if chunk:
                chunks.append(chunk)
            if not message.get("more_body", False):
                break
        messages = iter(chunks)

        async def replay():
            try:
                chunk = next(messages)
            except StopIteration:
                return await receive()
            return {"type": "http.request", "body": chunk, "more_body": bool(chunk)}

        # The final empty event terminates the multipart request, even if the
        # last transport chunk also carried bytes.
        chunks.append(b"")
        await self.app(scope, replay, send)


app.add_middleware(UploadLimit)


ARTIFACTS = Path(os.getenv("RETINA_ARTIFACTS", "artifacts"))
DATA = Path(os.getenv("RETINA_DATA", "data/raw"))
MANIFEST = Path(os.getenv("RETINA_MANIFEST", "data/manifests-v2/splits.csv"))
PUBLIC_EVIDENCE = Path(os.getenv("RETINA_PUBLIC_EVIDENCE", Path(__file__).with_name("public_evidence.json")))


def hosted_mode():
    return os.getenv("RETINA_HOSTED", "").lower() in {"1", "true", "yes"}


class Clinical(BaseModel):
    age: float | None = Field(None, ge=18, le=100, allow_inf_nan=False)
    hba1c: float | None = Field(None, ge=3, le=18, allow_inf_nan=False)


class Review(BaseModel):
    status: Literal["reviewed", "needs_followup"]


class Quality(BaseModel):
    brightness: float
    contrast: float
    blur: float
    dark_fraction: float
    clipped_fraction: float
    flags: list[str]
    review: bool


class Prediction(BaseModel):
    id: str
    model_version: str
    grade: int = Field(ge=0, le=4)
    probabilities: list[float] = Field(min_length=5, max_length=5)
    confidence: float
    status: Literal["review", "scored"]
    priority: str
    quality: Quality
    missing_features: list[str]
    model_type: str
    explanation_methods: list[str]


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else None


@lru_cache(maxsize=1)
def public_evidence():
    """Load a checked-in aggregate-only bundle only when its sidecar matches."""
    sidecar = PUBLIC_EVIDENCE.with_suffix(".sha256")
    if not PUBLIC_EVIDENCE.is_file() or not sidecar.is_file():
        return None
    expected = sidecar.read_text().split()[0]
    actual = hashlib.sha256(PUBLIC_EVIDENCE.read_bytes()).hexdigest()
    data = read_json(PUBLIC_EVIDENCE)
    if expected != actual or not isinstance(data, dict) or data.get("schema") != "retinalens-public-evidence-v1":
        return None
    return data


def envelope(data):
    return {"status": "available" if data is not None else "pending", "data": data}


def connection():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(ARTIFACTS / "audit.sqlite", timeout=8)
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE IF NOT EXISTS events (
        id TEXT PRIMARY KEY, at TEXT, version TEXT, quality TEXT, status TEXT,
        confidence REAL, latency_ms REAL, age_bin INTEGER, hba1c_bin INTEGER,
        explanation INTEGER, review TEXT)""")
    db.execute("""CREATE TABLE IF NOT EXISTS actions (
        id TEXT PRIMARY KEY, at TEXT, action TEXT, version TEXT, request_id TEXT, metadata TEXT)""")
    return db


def audit_event(version, quality_status, status, confidence, elapsed, clinical=None):
    identifier = str(uuid.uuid4())
    clinical = clinical or Clinical()
    with connection() as db:
        db.execute("INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
            identifier, datetime.now(timezone.utc).isoformat(), version, quality_status, status,
            confidence, elapsed, int(clinical.age // 10) if clinical.age is not None else None,
            int(clinical.hba1c) if clinical.hba1c is not None else None, 0, "pending"))
    return identifier


def audit_action(action, version=None, request_id=None, metadata=None):
    """Append privacy-minimized operational events. This SQLite log is not tamper-evident."""
    with connection() as db:
        db.execute("INSERT INTO actions VALUES (?,?,?,?,?,?)", (
            str(uuid.uuid4()), datetime.now(timezone.utc).isoformat(), action, version, request_id,
            json.dumps(metadata or {}, sort_keys=True)))


@lru_cache(maxsize=1)
def cached_model(path, fingerprint):
    model, checkpoint = load_model(path)
    if checkpoint["config"]["smoke"] or "temperature" not in checkpoint or "version" not in checkpoint:
        raise ValueError("A calibrated full-model checkpoint is required")
    return model, checkpoint


@lru_cache(maxsize=4)
def manifest_fingerprint(path, fingerprint):
    return digest(path)


def split_matches(report):
    if not report or not MANIFEST.is_file():
        return False
    stat = MANIFEST.stat()
    return report.get("split_sha") == manifest_fingerprint(MANIFEST, (stat.st_ino, stat.st_mtime_ns, stat.st_size))


def dataset_artifact(name):
    directory = ARTIFACTS / "integrity-v2" if MANIFEST.parent.name == "manifests-v2" else ARTIFACTS
    return directory / name


def current_evaluation():
    report = read_json(ARTIFACTS / "final" / "evaluation.json")
    return report if split_matches(report) else None


def evidence_or_local(name, local):
    return local if local is not None else (public_evidence() or {}).get(name)


def active_model():
    configured = os.getenv("RETINA_MODEL")
    path = Path(configured) if configured else ARTIFACTS / "v2-release" / "model.pt"
    if path.is_file():
        try:
            stat = path.stat()
            model, checkpoint = cached_model(str(path), (stat.st_ino, stat.st_mtime_ns, stat.st_size))
            if split_matches(checkpoint) and (configured or approved_default_checkpoint(path, checkpoint)):
                return model, checkpoint
        except (ValueError, KeyError, RuntimeError, OSError, EOFError, pickle.UnpicklingError):
            pass
    raise HTTPException(503, "Calibrated full-model weights are unavailable")


def approved_default_checkpoint(path, checkpoint):
    """Only auto-serve an imported v2 release that matches its immutable evidence."""
    release = ARTIFACTS / "v2-release"
    lock = read_json(release / "selection-lock.json")
    evaluation = current_evaluation()
    if not lock or not evaluation or path != release / "model.pt":
        return False
    return (lock.get("checkpoint_sha") == digest(path) == checkpoint.get("checkpoint_sha", digest(path))
            and evaluation.get("checkpoint_sha") == lock.get("checkpoint_sha")
            and evaluation.get("release_lock_sha") == digest(release / "selection-lock.json"))


async def decoded(request, file):
    if hosted_mode():
        raise HTTPException(503, "Image uploads are disabled in this hosted academic demonstration. No public health-image retention safeguards are configured.")
    try:
        if file.content_type not in {"image/png", "image/jpeg"}:
            raise HTTPException(415, "Use a PNG or JPEG image upload.")
        if int(request.headers.get("content-length", "0")) > MAX_BYTES + 65_536:
            raise HTTPException(413, "Upload exceeds 12 MiB")
        content = await file.read(MAX_BYTES+1)
        if len(content) > MAX_BYTES:
            raise HTTPException(413, "Upload exceeds 12 MiB")
        return upload(content)
    except (ValueError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise HTTPException(422, "Unreadable image. Use a PNG or JPEG within the size limits.") from None
    finally:
        await file.close()


def clinical_values(age, hba1c):
    try:
        return Clinical(age=age, hba1c=hba1c)
    except ValidationError:
        raise HTTPException(422, "Age must be 18–100 and HbA1c must be 3–18 percent.") from None


@app.get("/health")
def health():
    return {"status": "ok", "service": "RetinaLens", "hosted_mode": hosted_mode(),
            "docs": "/docs", "health": "/health", "readiness": "/ready"}


@app.get("/ready")
def ready():
    """Readiness is true only when the approved imported model can be served."""
    try:
        _, checkpoint = active_model()
    except HTTPException as error:
        return JSONResponse({"status": "unavailable", "detail": error.detail}, status_code=503)
    return {"status": "ready", "version": checkpoint["version"],
            "evaluation_available": current_evaluation() is not None}


@app.get("/model")
def model_status():
    try:
        _, checkpoint = active_model()
    except HTTPException:
        return envelope(None)
    return envelope({"version": checkpoint["version"], "config": checkpoint["config"],
                     "abstain_below": checkpoint["abstain_below"]})


@app.get("/dataset")
def dataset():
    return envelope(evidence_or_local("dataset", read_json(dataset_artifact("dataset.json"))))


@app.get("/dataset/preprocessing")
def preprocessing_chart():
    path = dataset_artifact("preprocessing.png")
    if not path.is_file():
        raise HTTPException(404, "Preprocessing example pending")
    return FileResponse(path, media_type="image/png")


@app.get("/dataset/chart")
def dataset_chart():
    path = dataset_artifact("dataset-eda.png")
    if not path.is_file():
        raise HTTPException(404, "Dataset chart pending")
    return FileResponse(path, media_type="image/png")


@app.post("/clinical/validate", response_model=Clinical)
def validate_clinical(clinical: Clinical):
    return clinical


@app.post("/quality", response_model=Quality)
async def assess(request: Request, image: UploadFile = File(...)):
    return quality(await decoded(request, image))


@app.post("/predict", response_model=Prediction)
async def predict(request: Request, image: UploadFile = File(...),
                  age: float | None = Form(None), hba1c: float | None = Form(None)):
    start = time.perf_counter()
    try:
        clinical = clinical_values(age, hba1c)
        rgb = await decoded(request, image)
        quality_report = quality(rgb)
        model, checkpoint = active_model()
    except HTTPException as error:
        audit_event(None, None, f"http_{error.status_code}", None, (time.perf_counter()-start)*1000)
        raise
    config = checkpoint["config"]
    pixels, _ = prepare(rgb, config["size"], config["enhanced"])
    scores = predictor(model, checkpoint)([pixels], [[clinical.age, clinical.hba1c]])[0]
    grade, confidence = int(scores.argmax()), float(scores.max())
    review = quality_report["review"] or confidence < checkpoint["abstain_below"]
    status = "review" if review else "scored"
    version = checkpoint["version"]
    prediction_id = audit_event(version, "review" if quality_report["review"] else "pass",
                                status, confidence, (time.perf_counter()-start)*1000, clinical)
    return dict(id=prediction_id, model_version=version, grade=grade, probabilities=scores.tolist(),
                confidence=confidence, status=status,
                priority="human_review" if review else "referable_model_grade" if grade >= 2 else "routine_model_grade",
                quality=quality_report, missing_features=[k for k, v in clinical.model_dump().items() if v is None],
                model_type="multimodal" if model.clinical is not None else "image-only",
                explanation_methods=["gradcam", "lime"] +
                (["shap", "lime-clinical"] if model.clinical is not None else []))


@app.post("/explain/{method}")
async def explain_image(method: Literal["gradcam", "shap", "lime", "lime-clinical"], request: Request,
                        image: UploadFile = File(...), grade: Annotated[int | None, Form(ge=0, le=4)] = None,
                        age: float | None = Form(None), hba1c: float | None = Form(None),
                        prediction_id: str | None = Form(None), version: str | None = Form(None),
                        opacity: Annotated[float, Form(ge=0, le=1)] = .55):
    clinical = clinical_values(age, hba1c)
    model, checkpoint = active_model()
    if version is not None and version != checkpoint["version"]:
        raise HTTPException(409, "Model version changed. Run screening again.")
    try:
        result = explain(model, checkpoint, await decoded(request, image),
                         [clinical.age, clinical.hba1c], grade, method, opacity=opacity)
    except ImportError:
        raise HTTPException(503, "Optional explanation dependencies are unavailable") from None
    except ValueError as error:
        raise HTTPException(422, str(error)) from None
    if prediction_id:
        with connection() as db:
            db.execute("UPDATE events SET explanation=1 WHERE id=? AND version=?",
                       (prediction_id, checkpoint["version"]))
    audit_action("explanation_generated", checkpoint["version"], prediction_id,
                 {"method": method, "class": result["class"]})
    result["model_version"] = checkpoint["version"]
    return result


@lru_cache(maxsize=1)
def validation_samples(path, modified):
    frame = pd.read_csv(path)
    # UI demos must not cause another inference pass over the held-out split.
    return frame[frame.split == "validation"].set_index("id_code")


def sample_frame():
    if not MANIFEST.is_file():
        raise HTTPException(404, "Split manifest pending")
    return validation_samples(str(MANIFEST), MANIFEST.stat().st_mtime_ns)


@app.get("/samples")
def samples(limit: int = Query(24, ge=1, le=100)):
    if not MANIFEST.is_file():
        return envelope(None)
    frame = sample_frame().head(limit).reset_index()[["id_code", "age", "hba1c"]]
    return envelope(frame.astype(object).where(pd.notnull(frame), None).to_dict("records"))


@app.get("/samples/{sample}")
def sample_image(sample: str):
    frame = sample_frame()
    if sample not in frame.index:
        raise HTTPException(404, "Validation image unavailable")
    path = DATA / "train_images" / Path(frame.loc[sample, "file"]).name
    if not path.is_file():
        raise HTTPException(404, "Validation image unavailable")
    return FileResponse(path, media_type="image/png")


@app.get("/experiments")
@app.get("/comparison")
def experiments():
    reports = [read_json(path) for path in sorted((ARTIFACTS / "runs").glob("*/validation.json"))]
    return envelope(evidence_or_local("comparison", [report for report in reports if split_matches(report)] or None))


@app.get("/selection")
def selection():
    report = read_json(ARTIFACTS / "selection.json")
    local = report if split_matches(report) else None
    return envelope(evidence_or_local("selection", local))


@app.get("/evaluation")
def evaluation():
    return envelope(evidence_or_local("evaluation", current_evaluation()))


@app.get("/evaluation/chart")
def evaluation_chart():
    path = ARTIFACTS / "final" / "evaluation.png"
    if current_evaluation() is None or not path.is_file():
        raise HTTPException(404, "Evaluation chart pending")
    return FileResponse(path, media_type="image/png")


@app.get("/calibration")
def calibration():
    final = evidence_or_local("evaluation", current_evaluation())
    if not final:
        return envelope(None)
    keys = ("ece", "brier", "nll", "reliability", "confidence_histogram")
    return envelope({phase: {key: final[phase][key] for key in keys} for phase in ("before", "after")})


@app.get("/errors")
def errors(category: str | None = None, limit: int = Query(50, ge=1, le=200)):
    records = read_json(ARTIFACTS / "final" / "errors.json") if current_evaluation() else None
    if records is None:
        summary = (public_evidence() or {}).get("error_summary")
        return envelope({"aggregate_only": True, "categories": summary} if summary else None)
    return envelope([
        row for row in records if not category or category in row["categories"]][:limit])


@app.get("/errors/explanations/{name}")
def error_explanation(name: str):
    if current_evaluation() is None or not re.fullmatch(r"[a-zA-Z0-9_-]+\.json", name):
        raise HTTPException(404, "Explanation unavailable")
    data = read_json(ARTIFACTS / "final" / name)
    if data is None or "method" not in data:
        raise HTTPException(404, "Explanation unavailable")
    return data


@app.get("/explanations/supplementary")
def supplementary_explanations():
    """Validation-only multimodal explanation evidence; never selected-model evidence."""
    summary = read_json(ARTIFACTS / "final" / "supplementary-clinical-explanation-summary.json")
    if summary is None and hosted_mode():
        summary = (public_evidence() or {}).get("explainability", {}).get("supplementary_explanations")
    return envelope(summary)


@app.get("/registry")
def registry():
    if not (ARTIFACTS / "mlflow.sqlite").exists() and "MLFLOW_TRACKING_URI" not in os.environ:
        return envelope(None)
    try:
        from retinaiq.operations import MODEL, tracking
        client = tracking().MlflowClient()
        items = client.search_model_versions(f"name = '{MODEL}'")
        return envelope([{"version": item.version, "aliases": item.aliases, "tags": item.tags} for item in items])
    except ImportError:
        return envelope(None)


@app.get("/mlops/status")
def mlops_status():
    """Allowlisted local MLOps state; no filesystem or credential disclosure."""
    payload = {"mlflow_tracking": "unavailable", "runs": 0, "registered_models": 0,
               "release_lock": (ARTIFACTS / "v2-release" / "selection-lock.json").is_file(),
               "dvc_pipeline": Path("dvc.yaml").is_file(), "ci_workflow": Path(".github/workflows/ci.yml").is_file()}
    try:
        from retinaiq.operations import tracking
        client = tracking().MlflowClient()
        experiments = client.search_experiments()
        payload["mlflow_tracking"] = "local"
        payload["runs"] = sum(len(client.search_runs([item.experiment_id])) for item in experiments)
        payload["registered_models"] = len(client.search_registered_models())
    except (ImportError, OSError, RuntimeError):
        pass
    if hosted_mode() and public_evidence() and not (ARTIFACTS / "mlflow.sqlite").exists():
        payload.update((public_evidence() or {}).get("mlops", {}))
    return envelope(payload)


@app.get("/audit")
def records(limit: int = Query(50, ge=1, le=200)):
    if hosted_mode():
        return envelope(None)
    with connection() as db:
        rows = db.execute("""SELECT id,at,version,quality,status,confidence,latency_ms,
                            explanation,review FROM events ORDER BY at DESC LIMIT ?""", (limit,))
        return envelope([dict(row) for row in rows])


@app.get("/audit/actions")
def actions(limit: int = Query(50, ge=1, le=200)):
    if hosted_mode():
        return envelope(None)
    with connection() as db:
        rows = db.execute("SELECT id,at,action,version,request_id,metadata FROM actions ORDER BY at DESC LIMIT ?", (limit,))
        return envelope([{**dict(row), "metadata": json.loads(row["metadata"])} for row in rows])


@app.post("/audit/{prediction_id}/review", response_model=Review)
def review_prediction(prediction_id: uuid.UUID, review: Review):
    if hosted_mode():
        raise HTTPException(503, "Hosted audit review is disabled because Render Free storage is ephemeral.")
    identifier = str(prediction_id)
    with connection() as db:
        result = db.execute("UPDATE events SET review=? WHERE id=? AND version IS NOT NULL",
                            (review.status, identifier))
        if not result.rowcount:
            raise HTTPException(404, "Scored request unavailable")
        db.execute("""CREATE TABLE IF NOT EXISTS review_history (
            prediction_id TEXT, at TEXT, status TEXT)""")
        db.execute("INSERT INTO review_history VALUES (?,?,?)",
                   (identifier, datetime.now(timezone.utc).isoformat(), review.status))
    audit_action("review_updated", request_id=identifier, metadata={"status": review.status})
    return review


@app.get("/monitoring")
def monitoring():
    with connection() as db:
        rows = [dict(row) for row in db.execute("SELECT * FROM events ORDER BY at DESC LIMIT 1000")]
    scored = [row for row in rows if row["confidence"] is not None]
    baseline = read_json(dataset_artifact("dataset.json"))
    metrics = {"source": "local runtime requests", "requests": len(rows), "scored": len(scored),
               "errors": len(rows)-len(scored), "quality_review": sum(r["quality"] == "review" for r in rows),
               "abstention": sum(r["status"] == "review" for r in rows),
               "median_confidence": float(np.median([r["confidence"] for r in scored])) if scored else None,
               "p95_ms": float(np.quantile([r["latency_ms"] for r in rows], .95)) if rows else None,
               "outcome_labels": "unavailable"}
    if scored:
        from collections import Counter
        reference = pd.read_csv(MANIFEST) if baseline and MANIFEST.is_file() else None
        metrics["clinical"] = {}
        for feature, step in (("age", 10), ("hba1c", 1)):
            counts = Counter(r[f"{feature}_bin"] for r in scored if r[f"{feature}_bin"] is not None)
            drift = None
            if reference is not None and counts:
                train = reference.loc[reference.split == "train", feature].dropna()
                prior = Counter((train // step).astype(int))
                keys = sorted(set(counts) | set(prior))
                observed = np.array([counts[k] + .5 for k in keys])
                expected = np.array([prior[k] + .5 for k in keys])
                observed /= observed.sum()
                expected /= expected.sum()
                drift = float((rel_entr(observed, expected) + rel_entr(expected, observed)).sum())
            metrics["clinical"][feature] = {"counts": dict(counts), "psi_vs_simulated_train": drift}
    return envelope(metrics)


@app.get("/governance")
def governance():
    path = Path("docs/compliance-checklist.md")
    return envelope({"academic_only": True, "checklist": path.read_text()} if path.is_file() else None)
