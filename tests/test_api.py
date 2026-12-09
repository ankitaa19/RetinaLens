from io import BytesIO

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from backend import main
from retinaiq.explain import explain
from retinaiq.models import RetinaNet
from retinaiq.study import digest


@pytest.fixture
def environment(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    monkeypatch.setattr(main, "ARTIFACTS", tmp_path)
    manifest = tmp_path / "splits.csv"
    manifest.write_text("id_code,split\nfixture,test\n")
    monkeypatch.setattr(main, "MANIFEST", manifest)
    monkeypatch.setenv("RETINA_MODEL", str(tmp_path / "model.pt"))
    rgb = np.random.default_rng(41).integers(25, 220, (64, 64, 3), dtype=np.uint8)
    stream = BytesIO()
    Image.fromarray(rgb).save(stream, format="PNG")
    return TestClient(main.app), {"image": ("fixture.png", stream.getvalue(), "image/png")}, tmp_path


def checkpoint(path, smoke=False, stale=False):
    model = RetinaNet("mobile", True)
    torch.save(dict(
        config={"smoke": smoke, "size": 64, "backbone": "mobile", "enhanced": False, "multimodal": True},
        weights=model.state_dict(), version="pytest-fixture", temperature=1.,
        split_sha="historical" if stale else digest(path / "splits.csv"),
        abstain_below=.95, scaler={"median": [55., 6.], "mean": [55., 6.], "scale": [10., 1.]},
        background=[[40., 5.], [55., 6.], [65., 7.], [70., 8.]]), path / "model.pt")


def test_quality_invalid_upload_and_clinical_validation(environment):
    client, files, _ = environment
    assert client.get("/health").json()["status"] == "ok"
    quality = client.post("/quality", files=files, headers={"origin": "http://127.0.0.1:3015"})
    assert quality.status_code == 200
    assert quality.headers["access-control-allow-origin"] == "http://127.0.0.1:3015"
    assert client.post("/quality", files={"image": ("fake.png", b"invalid")}).status_code == 422
    assert client.post("/quality", files={"image": ("fixture.txt", files["image"][1], "text/plain")}).status_code == 415
    assert client.post("/clinical/validate", json={"age": 120}).status_code == 422
    assert client.post("/predict", files=files, data={"hba1c": 40}).status_code == 422


def test_missing_and_smoke_models_are_unavailable(environment):
    client, files, path = environment
    assert client.get("/model").json()["status"] == "pending"
    assert client.get("/ready").status_code == 503
    assert client.post("/predict", files=files).status_code == 503
    checkpoint(path, smoke=True)
    assert client.post("/predict", files=files).status_code == 503
    checkpoint(path, stale=True)
    assert client.post("/predict", files=files).status_code == 503


def test_fixture_prediction_and_audit(environment):
    client, files, path = environment
    checkpoint(path)
    assert client.get("/ready").json()["status"] == "ready"
    response = client.post("/predict", files=files, data={"age": 55})
    assert response.status_code == 200
    data = response.json()
    assert data["model_version"] == "pytest-fixture"
    assert sum(data["probabilities"]) == pytest.approx(1)
    assert data["status"] == "review"
    explanation = client.post("/explain/gradcam", files=files, data={
        "grade": data["grade"], "prediction_id": data["id"], "version": data["model_version"]})
    assert explanation.status_code == 200
    payload = explanation.json()
    if payload["attention_status"] == "available":
        assert payload["overlay"].startswith("data:image/jpeg;base64,")
        assert payload["heatmap"].startswith("data:image/jpeg;base64,")
    else:
        assert payload["attention_status"] == "unavailable_empty"
        assert "overlay" not in payload and "heatmap" not in payload
    # This random-weight fixture is synthetic. It checks hook cleanup, not clinical explanation validity.
    assert not main.active_model()[0].encoder[-1]._forward_hooks
    assert not main.active_model()[0].encoder[-1]._backward_hooks
    assert client.get("/audit").json()["data"][0]["explanation"] == 1
    actions = client.get("/audit/actions").json()["data"]
    assert actions[0]["action"] == "explanation_generated"
    review = client.post(f'/audit/{data["id"]}/review', json={"status": "reviewed"})
    assert review.status_code == 200
    assert client.get("/audit").json()["data"][0]["review"] == "reviewed"
    assert client.get("/monitoring").json()["data"]["scored"] == 1


def test_supplementary_explanation_is_explicitly_pending_without_import(environment):
    client, _, _ = environment
    assert client.get("/explanations/supplementary").json()["status"] == "pending"


def test_mlops_status_uses_allowlisted_operational_fields(environment):
    client, _, _ = environment
    data = client.get("/mlops/status").json()["data"]
    assert set(data) == {"mlflow_tracking", "runs", "registered_models", "release_lock", "dvc_pipeline", "ci_workflow"}


@pytest.mark.parametrize("method,module", [("shap", "shap"), ("lime", "lime"), ("lime-clinical", "lime")])
def test_optional_explainers(environment, method, module):
    pytest.importorskip(module)
    client, files, path = environment
    checkpoint(path)
    response = client.post(f"/explain/{method}", files=files, data={"grade": 2, "age": 55, "hba1c": 6})
    assert response.status_code == 200
    assert response.json()["class"] == 2


def test_upload_body_limit(environment):
    client, _, _ = environment
    response = client.post("/quality", content=b"oversized",
                           headers={"content-length": str(main.MAX_BYTES * 2)})
    assert response.status_code == 413


def test_gradcam_empty_map_is_explicitly_unavailable(environment):
    _, files, path = environment
    checkpoint(path)
    model, metadata = main.cached_model(str(path / "model.pt"),
                                        (path.joinpath("model.pt").stat().st_ino,
                                         path.joinpath("model.pt").stat().st_mtime_ns,
                                         path.joinpath("model.pt").stat().st_size))
    for parameter in model.parameters():
        parameter.data.zero_()
    image = Image.open(BytesIO(files["image"][1])).convert("RGB")
    result = explain(model, metadata, np.asarray(image), [55., 6.], 0, "gradcam")
    assert result["attention_status"] == "unavailable_empty"
    assert "heatmap" not in result and "overlay" not in result


def test_gradcam_rejects_nonfinite_activations(environment):
    _, files, path = environment
    checkpoint(path)
    model, metadata = main.cached_model(str(path / "model.pt"),
                                        (path.joinpath("model.pt").stat().st_ino,
                                         path.joinpath("model.pt").stat().st_mtime_ns,
                                         path.joinpath("model.pt").stat().st_size))
    next(model.encoder.parameters()).data.fill_(float("nan"))
    image = Image.open(BytesIO(files["image"][1])).convert("RGB")
    with pytest.raises(ValueError, match="unavailable or non-finite"):
        explain(model, metadata, np.asarray(image), [55., 6.], 0, "gradcam")
