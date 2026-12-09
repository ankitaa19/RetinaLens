import hashlib

import cv2
import numpy as np
import pandas as pd
import pytest
import json
from pathlib import Path
from zipfile import ZipFile

from retinaiq.integrity import EDGE_MIN, SIZE, SSIM_MIN, assign, compare, gradient
from retinaiq.study import digest


def test_spatial_metrics_confirm_shifted_detail_and_reject_different_detail():
    rng = np.random.default_rng(41)
    a = cv2.GaussianBlur(rng.random((SIZE, SIZE), dtype=np.float32), (5, 5), 1.)
    b = cv2.warpAffine(a, np.float32([[1, 0, 3], [0, 1, -2]]), (SIZE, SIZE))
    other = cv2.GaussianBlur(rng.random((SIZE, SIZE), dtype=np.float32), (5, 5), 1.)
    interior = np.zeros((SIZE, SIZE), dtype=bool)
    interior[24:-24, 24:-24] = True
    window = cv2.createHanningWindow((SIZE, SIZE), cv2.CV_32F)
    ga = gradient(a)
    original = ga.copy()
    score, corr, *_ = compare(a, b, ga, gradient(b), window, interior)
    assert score >= SSIM_MIN and corr >= EDGE_MIN
    score, corr, *_ = compare(a, other, ga, gradient(other), window, interior)
    assert score < SSIM_MIN or corr < EDGE_MIN
    assert np.array_equal(ga, original)


def test_quarantine_covers_conflicting_exact_component_and_verified_links():
    frame = pd.DataFrame({"id_code": [f"image-{i:02}" for i in range(60)],
                          "diagnosis": [i % 5 for i in range(60)], "split": "train"})
    exact = pd.DataFrame([("image-00", "image-05"), ("image-00", "image-01")], columns=["left", "right"])
    near = pd.DataFrame([("image-05", "image-06"), ("image-20", "image-25"), ("image-30", "image-31")], columns=["left", "right"])
    split = assign(frame, exact, near, seed=41)
    quarantine = split.loc[split.split == "quarantine"].set_index("id_code").exclusion_reason.to_dict()
    assert quarantine == {"image-00": "conflicting_exact_labels", "image-01": "conflicting_exact_labels",
                          "image-05": "conflicting_exact_labels",
                          "image-06": "verified_connection_to_conflicting_exact_group",
                          "image-30": "conflicting_verified_near_labels",
                          "image-31": "conflicting_verified_near_labels"}
    assert split.groupby("group").split.nunique().max() == 1
    assert split.id_code.is_unique and len(split) == len(frame)
    assert split.equals(assign(frame, exact, near, seed=41))


@pytest.mark.research_artifacts
def test_frozen_manifest_matches_approved_digest_and_final_source_archive():
    root = Path(__file__).resolve().parents[1]
    manifest = root / "data/manifests-v2/splits.csv"
    expected = json.loads((root / "configs/dataset-v2.json").read_text())["manifest_sha"]
    assert manifest.is_file() and digest(manifest) == expected
    archive = root / "artifacts/kaggle/RetinaIQ-Kaggle-Final-v3.zip"
    with ZipFile(archive) as bundle:
        assert digest(manifest) == hashlib.sha256(bundle.read("data/manifests-v2/splits.csv")).hexdigest()


def test_manifest_digest_fixture_rejects_corruption(tmp_path):
    manifest = tmp_path / "splits.csv"
    manifest.write_text("id_code,split\nfixture,validation\n")
    approved = digest(manifest)
    assert digest(manifest) == approved
    manifest.write_text("id_code,split\nfixture,test\n")
    assert digest(manifest) != approved


def test_archive_integrity_fixture_detects_corrupt_member(tmp_path):
    archive = tmp_path / "evidence.zip"
    with ZipFile(archive, "w") as bundle:
        bundle.writestr("data/manifests-v2/splits.csv", "id_code,split\nfixture,validation\n")
    with ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        assert hashlib.sha256(bundle.read("data/manifests-v2/splits.csv")).hexdigest() == hashlib.sha256(
            b"id_code,split\nfixture,validation\n").hexdigest()
    # A different archive member is detectable against the expected digest.
    tampered = tmp_path / "tampered.zip"
    with ZipFile(tampered, "w") as bundle:
        bundle.writestr("data/manifests-v2/splits.csv", "id_code,split\nfixture,test\n")
    with ZipFile(tampered) as bundle:
        assert hashlib.sha256(bundle.read("data/manifests-v2/splits.csv")).hexdigest() != hashlib.sha256(
            b"id_code,split\nfixture,validation\n").hexdigest()
        with pytest.raises(KeyError):
            bundle.read("artifacts/v2-release/model.pt")


def test_dvc_marks_frozen_v2_outputs_persistent():
    root = Path(__file__).resolve().parents[1]
    pipeline = (root / "dvc.yaml").read_text()
    assert "data/manifests-v2:\n          cache: false\n          persist: true" in pipeline
    assert "artifacts/integrity-v2/candidate-scores.csv:\n          cache: false\n          persist: true" in pipeline
