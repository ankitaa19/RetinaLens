import json
from pathlib import Path

import numpy as np
import pytest
import torch

from retinaiq.models import RetinaNet
from retinaiq.operations import MODEL, approve, track, tracking
from retinaiq.study import digest


def test_registry_candidate_and_checked_approval(tmp_path, monkeypatch):
    pytest.importorskip("mlflow")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'fixture.sqlite'}")
    requirements = Path("requirements.txt").read_text()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "requirements.txt").write_text(requirements)
    out = tmp_path / "fixture"
    out.mkdir()
    # Package only repository code into the local test flavor.
    (tmp_path / "retinaiq").mkdir()
    config = {"smoke": False, "size": 32, "backbone": "mobile", "multimodal": False}
    model = RetinaNet("mobile")
    checkpoint = out / "model.pt"
    torch.save(dict(config=config, weights=model.state_dict(), temperature=1.0), checkpoint)
    report = dict(phase="validation", version=out.name, config=config, split_sha="fixture-split",
                  history=[], after={"qwk": 0.0}, baseline=None)
    (out / "validation.json").write_text(json.dumps(report))
    track(out, report)
    mlflow = tracking()
    client = mlflow.MlflowClient()
    version = client.get_model_version_by_alias(MODEL, "candidate").version
    loaded = mlflow.pyfunc.load_model(f"models:/{MODEL}@candidate")
    scores = loaded.predict({"image": np.zeros((1, 3, 32, 32), dtype=np.float32),
                             "clinical": np.zeros((1, 2), dtype=np.float32)})
    assert scores.shape == (1, 5)
    assert float(scores.sum()) == pytest.approx(1)
    evidence = out / "held-out-fixture.json"
    evaluation = dict(split="test", version=out.name, split_sha="fixture-split",
                      checkpoint_sha="mismatch")
    evidence.write_text(json.dumps(evaluation))
    with pytest.raises(ValueError):
        approve(version, evidence, "Fixture reviewer")
    evaluation["checkpoint_sha"] = digest(checkpoint)
    evidence.write_text(json.dumps(evaluation))
    approve(version, evidence, "Fixture reviewer")
    assert client.get_model_version_by_alias(MODEL, "approved").version == version
