import argparse
import json

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from retinaiq.kaggle_release import rank
from retinaiq.models import BACKBONES, RetinaNet
from retinaiq.train import initialize_device, run


@pytest.mark.parametrize("backbone", list(BACKBONES))
def test_backbone_freeze_and_fusion(backbone):
    torch.set_num_threads(2)
    model = RetinaNet(backbone, multimodal=True)
    model.freeze().train()
    assert not any(parameter.requires_grad for parameter in model.encoder.parameters())
    assert not model.encoder[-1].training
    with torch.no_grad():
        assert model(torch.zeros(2, 3, 64, 64), torch.zeros(2, 2)).shape == (2, 5)
    model.freeze(selective=True).train()
    assert any(parameter.requires_grad for parameter in model.encoder[-1].parameters())
    assert model.encoder[-1].training
    assert not any(parameter.requires_grad for parameter in model.encoder[0].parameters())


def test_cuda_initialization_precedes_memory_statistics(monkeypatch):
    """Regression for Kaggle subprocesses rejecting an unindexed CUDA device."""
    events = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "set_device", lambda index: events.append(("set", index)))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda index: events.append(("sync", index)))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda index: events.append(("reset", index)))
    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: events.append(("probe", kwargs["device"])) or object())
    device, index = initialize_device(torch.device("cuda", 0))
    assert (device.type, device.index, index) == ("cuda", 0, 0)
    assert events == [("set", 0), ("probe", torch.device("cuda", 0)), ("sync", 0), ("reset", 0)]


def test_chunk_resume_matches_uninterrupted_weights(tmp_path):
    raw = tmp_path / "raw"
    directory = raw / "train_images"
    directory.mkdir(parents=True)
    rows = []
    rng = np.random.default_rng(41)
    for split in ("train", "validation"):
        for grade in range(5):
            name = f"{split}-{grade}"
            rgb = rng.integers(25, 220, (48, 48, 3), dtype=np.uint8)
            Image.fromarray(rgb).save(directory / f"{name}.png")
            rows.append(dict(id_code=name, file=f"{name}.png", split=split, diagnosis=grade,
                             age=40+grade, hba1c=5+grade))
    # An inaccessible test image catches any unintended test-image reads during training.
    rows.append(dict(id_code="heldout", file="missing.png", split="test", diagnosis=0, age=1000, hba1c=1000))
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(dict(size=32, seed=41, batch=5, workers=0, epochs=2, freeze_epochs=2,
                                      patience=3, lr=.001, backbone="mobile", multimodal=True, enhanced=False,
                                      pretrained=False, smoke=True, limit_per_class=1, optimizer="adamw",
                                      ordinal_weight=0, defer_calibration=True)))
    arguments = dict(config=config, manifest=manifest, raw=raw, device="cpu", backbone=None, multimodal=None,
                     enhanced=None, ordinal_weight=None, baseline=None, mlflow=False, batch=None,
                     workers=None, amp=None)
    chunked, complete = tmp_path / "chunked", tmp_path / "complete"
    run(argparse.Namespace(**arguments, out=chunked, resume=False, session_epochs=1))
    assert (chunked / "resume.pt").is_file()
    assert not (chunked / "validation.json").exists()
    run(argparse.Namespace(**arguments, out=chunked, resume=True, session_epochs=1))
    run(argparse.Namespace(**arguments, out=complete, resume=False, session_epochs=None))
    a = torch.load(chunked / "model.pt", weights_only=True)
    b = torch.load(complete / "model.pt", weights_only=True)
    assert all(torch.equal(weights, b["weights"][key]) for key, weights in a["weights"].items())
    assert a["scaler"]["mean"] == [42, 7]
    assert "temperature" not in a
    with np.load(chunked / "validation-logits.npz") as evidence:
        assert evidence["ids"].tolist() == [f"validation-{grade}" for grade in range(5)]


def test_ranking_prioritizes_referable_then_severe_recall():
    def report(name, referral, severe, latency):
        return dict(version=name, selection_cpu_p95_ms=latency,
                    before=dict(qwk=.7, referable_recall=referral, recall=[.8, .8, .8, severe, severe],
                                macro_recall=.8))

    assert sorted([report("fast", .7, .9, 15), report("moderate", .8, .7, 25),
                   report("severe", .8, .9, 40)], key=rank)[0]["version"] == "severe"


def test_release_binds_calibration_to_validation_and_guards_holdout(tmp_path, monkeypatch):
    from retinaiq import kaggle_release
    from retinaiq.evaluate import run as evaluate
    from retinaiq.study import digest

    manifest = tmp_path / "splits.csv"
    validation = [f"validation-{grade}" for grade in range(5)]
    pd.DataFrame(dict(split=["validation"]*5, id_code=validation, diagnosis=range(5))).to_csv(
        manifest, index=False)
    split_sha = digest(manifest)
    monkeypatch.setattr(kaggle_release, "approved_policy", lambda: {"manifest_sha": split_sha})
    monkeypatch.setattr(kaggle_release, "benchmark", lambda *args: {"cpu_p95_ms": 25.0})
    candidate = tmp_path / "runs" / "mobile-baseline"
    candidate.mkdir(parents=True)
    config = dict(backbone="mobile", enhanced=False, size=224, multimodal=False, smoke=False,
                  defer_calibration=True)
    model = RetinaNet("mobile")
    torch.save(dict(config=config, weights=model.state_dict()), candidate / "model.pt")
    logits = candidate / "validation-logits.npz"
    np.savez_compressed(logits, ids=np.array(validation), labels=np.arange(5), logits=np.eye(5))
    report = dict(phase="validation", version=candidate.name, baseline=None, split_sha=split_sha,
                  config=config, temperature=None, checkpoint_sha=digest(candidate / "model.pt"),
                  validation_logits_sha=digest(logits), before=dict(
                      qwk=1.0, referable_recall=1.0, recall=[1.0]*5, macro_recall=1.0))
    report_path = candidate / "validation.json"
    report_path.write_text(json.dumps(report))
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps(dict(candidate_versions=[candidate.name], max_cpu_p95_ms=100,
                                      minimum_confidence_coverage=.75)))
    released = tmp_path / "release"
    kaggle_release.release(candidate.parent, released, manifest, policy)
    locked = json.loads((released / "selection-lock.json").read_text())
    assert locked["checkpoint_sha"] == digest(released / "model.pt")
    assert json.loads((released / "validation.json").read_text())["temperature"] > 0
    with pytest.raises(ValueError, match="Explicit confirmation"):
        evaluate(argparse.Namespace(candidate=released, out=tmp_path / "holdout",
                                    raw=tmp_path / "raw", manifest=manifest))
    torch.save(dict(config=config), released / "model.pt")
    with pytest.raises(ValueError, match="locked, calibrated release"):
        evaluate(argparse.Namespace(candidate=released, out=tmp_path / "holdout",
                                    raw=tmp_path / "raw", manifest=manifest))
