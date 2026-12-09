import hashlib
import json

from fastapi.testclient import TestClient

from backend import main


def test_public_evidence_requires_matching_checksum(tmp_path, monkeypatch):
    evidence = tmp_path / "public_evidence.json"
    payload = {"schema": "retinalens-public-evidence-v1", "dataset": {"eligible": 1}}
    evidence.write_text(json.dumps(payload))
    evidence.with_suffix(".sha256").write_text(hashlib.sha256(evidence.read_bytes()).hexdigest())
    monkeypatch.setattr(main, "PUBLIC_EVIDENCE", evidence)
    main.public_evidence.cache_clear()
    assert main.public_evidence() == payload
    evidence.write_text("{}")
    main.public_evidence.cache_clear()
    assert main.public_evidence() is None


def test_hosted_mode_disables_uploads(monkeypatch):
    monkeypatch.setenv("RETINA_HOSTED", "true")
    client = TestClient(main.app)
    assert client.get("/health").json()["hosted_mode"] is True
    response = client.post("/quality", files={"image": ("x.png", b"x", "image/png")})
    assert response.status_code == 503
    monkeypatch.delenv("RETINA_HOSTED")
