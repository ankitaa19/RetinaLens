import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from retinaiq.metrics import operating_metrics, summarize, validation_cutoff
from retinaiq.trained_bundle import INDEX, REQUIRED, SUPPLEMENTARY_SUMMARY, import_bundle


def test_review_preserves_false_negatives_in_full_metrics():
    labels = np.array([0, 2, 3, 4])
    probabilities = np.array([[.8, .05, .05, .05, .05], [.7, .1, .1, .05, .05],
                              [.2, .2, .2, .3, .1], [.05, .05, .05, .05, .8]])
    quality = np.array([False, True, False, False])
    actual = summarize(labels, probabilities)
    triage = operating_metrics(labels, probabilities, quality, .5)
    assert actual["false_negatives"] == 1 and actual["referable_count"] == 3
    assert triage["accepted_diseased"] == 1 and triage["diseased_reviewed"] == 2
    assert triage["diseased_referred_or_reviewed"] == 3
    assert validation_cutoff(labels, probabilities, quality, .75) <= .30


def test_import_rejects_unexpected_member_before_extraction(tmp_path, monkeypatch):
    manifest = tmp_path / "split.csv"
    manifest.write_text("id_code,split\nsample,validation\n")
    from retinaiq import trained_bundle
    from retinaiq.study import digest
    monkeypatch.setattr(trained_bundle, "approved_policy", lambda: {"manifest_sha": digest(manifest)})
    archive = tmp_path / "bad.zip"
    with ZipFile(archive, "w") as bundle:
        for name in REQUIRED:
            bundle.writestr(name, "")
        bundle.writestr(INDEX, json.dumps({}))
        bundle.writestr("../outside", "fixture")
    with pytest.raises(ValueError, match="Unexpected"):
        import_bundle(archive, tmp_path, manifest, Path("data/raw"))
    assert not (tmp_path / "outside").exists()


def test_import_verified_fixture_and_cpu_inference(tmp_path, monkeypatch):
    import pandas as pd
    import torch
    from PIL import Image

    from retinaiq import trained_bundle
    from retinaiq.models import RetinaNet
    from retinaiq.study import digest
    from retinaiq.trained_bundle import FINAL, RELEASE

    source, target = tmp_path / "source", tmp_path / "target"
    (source / RELEASE).mkdir(parents=True)
    (source / FINAL).mkdir(parents=True)
    manifest = tmp_path / "split.csv"
    manifest.write_text("id_code,split,diagnosis,file,age,hba1c\n"
                        "val,validation,1,fixture.png,50,6\nheldout,test,2,missing.png,50,6\n")
    raw = tmp_path / "raw"
    (raw / "train_images").mkdir(parents=True)
    Image.new("RGB", (64, 64), (120, 70, 30)).save(raw / "train_images/fixture.png")
    split_sha = digest(manifest)
    monkeypatch.setattr(trained_bundle, "approved_policy",
                        lambda: {"manifest_sha": split_sha, "counts": {"test": 1}})
    config = dict(backbone="mobile", size=64, enhanced=False, multimodal=False, smoke=False)
    operating = dict(temperature=1., abstain_below=.2)
    weights = source / RELEASE / "model.pt"
    torch.save(dict(config=config, weights=RetinaNet("mobile").state_dict(), split_sha=split_sha,
                    temperature=1., operating_policy=operating,
                    scaler={"median": [50., 6.], "mean": [50., 6.], "scale": [1., 1.]}), weights)
    fields = dict(split_sha=split_sha, checkpoint_sha=digest(weights), version="fixture")
    validation = source / RELEASE / "validation.json"
    validation.write_text(json.dumps(fields))
    lock = source / RELEASE / "selection-lock.json"
    lock.write_text(json.dumps(dict(fields, config=config, operating_policy=operating,
                                    validation_sha=digest(validation))))
    (source / FINAL / "evaluation.json").write_text(json.dumps(dict(
        fields, split="test", after={"count": 1}, release_lock_sha=digest(lock))))
    (source / FINAL / "supplementary-clinical-explanation-summary.json").write_text(json.dumps(
        {"kind": "supplementary_validation_multimodal", "split": "validation"}))
    data = {"id_code": ["heldout"], "diagnosis": [2]}
    for prefix in ("original_probability_", "probability_"):
        data.update({f"{prefix}{grade}": [.2] for grade in range(5)})
    pd.DataFrame(data).to_csv(source / FINAL / "predictions.csv", index=False)
    members = set(REQUIRED) | {SUPPLEMENTARY_SUMMARY}
    for name in ("mobile", "efficient", "resnet"):
        for variant in ("baseline", "enhanced", "multimodal"):
            members.add(f"artifacts/runs/{name}-{variant}/validation.json")
    archive = tmp_path / "fixture.zip"
    with ZipFile(archive, "w") as bundle:
        for name in sorted(members):
            artifact = source / name
            if not artifact.exists():
                artifact.parent.mkdir(parents=True, exist_ok=True)
                artifact.write_text("fixture")
            bundle.write(artifact, name)
        bundle.writestr(INDEX, json.dumps({name: digest(source / name) for name in members}))
    import_bundle(archive, target, manifest, raw)
    local = json.loads((target / RELEASE / "local-cpu-verification.json").read_text())
    assert local["sample"] == "val"
    assert sum(local["probabilities"]) == pytest.approx(1)
    assert (target / "artifacts/selection.json").is_file()
