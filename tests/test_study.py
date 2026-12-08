from io import BytesIO

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from retinaiq.images import normalize, prepare, quality, upload
from retinaiq.metrics import summarize, temperature
from retinaiq.models import fit_clinical, transform_clinical
from retinaiq.study import grouped, partition, simulated


@pytest.fixture
def png():
    values = np.random.default_rng(41).integers(0, 200, (64, 64, 3), dtype=np.uint8)
    stream = BytesIO()
    Image.fromarray(values).save(stream, format="PNG")
    return stream.getvalue()


def test_decode_preprocessing_and_corruption(png):
    image = upload(png)
    pixels, _ = prepare(image, 48, True)
    assert normalize(pixels).shape == (3, 48, 48)
    assert np.array_equal(pixels, prepare(image, 48, True)[0])
    assert quality(np.zeros_like(image))["review"]
    with pytest.raises(OSError):
        upload(b"not an image")


def test_duplicate_graph_and_split():
    rows = [dict(id_code="a", sha256="a", pixel_sha256="x", phash=0),
            dict(id_code="b", sha256="b", pixel_sha256="x", phash=3),
            dict(id_code="c", sha256="c", pixel_sha256="z", phash=7)]
    exact, near = grouped(rows, 1)
    assert exact == [["a", "b"]]
    assert near == [["b", "c"]]
    assert len({row["group"] for row in rows}) == 1
    frame = pd.DataFrame([{"diagnosis": i % 5, "group": i//2} for i in range(100)])
    split = partition(frame, 41)
    assert set(split.split) == {"train", "validation", "test"}
    assert split.groupby("group")["split"].nunique().max() == 1
    assert split.equals(partition(frame, 41))


def test_clinical_features_are_seeded_and_label_independent():
    assert simulated("image-a", 41) == simulated("image-a", 41)
    assert simulated("image-a", 41) != simulated("image-a", 42)
    scaler = fit_clinical(pd.DataFrame({"age": [30., 50.], "hba1c": [5., 7.]}))
    assert np.allclose(transform_clinical([None, None], scaler), [0, 0])


def test_perfect_metrics_and_temperature():
    labels = np.arange(5).repeat(2)
    probabilities = np.eye(5)[labels] * .95 + .01
    result = summarize(labels, probabilities)
    assert result["qwk"] == result["macro_recall"] == result["referable_recall"] == 1
    assert result["referable_count"] == 6
    assert temperature(np.log(probabilities), labels) > 0


def test_audit_file_counts_and_exclusions(tmp_path):
    import csv
    import json

    from retinaiq.study import audit

    raw = tmp_path / "raw"
    images = raw / "train_images"
    images.mkdir(parents=True)
    rng = np.random.default_rng(41)
    labels = []
    for index in range(70):
        identifier = f"fixture-{index}"
        values = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        Image.fromarray(values).save(images / f"{identifier}.png")
        labels.append((identifier, index % 5))
    (images / "broken.png").write_bytes(b"invalid image")
    with (raw / "train.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id_code", "diagnosis"])
        writer.writerows([*labels, ("missing", 4), ("broken", 2), ("bad-label", "")])
    manifests, artifacts = tmp_path / "manifests", tmp_path / "artifacts"
    audit(raw, manifests, artifacts, 41, 0)
    report = json.loads((artifacts / "dataset.json").read_text())
    assert (report["rows"], report["pngs"], report["eligible"], report["exclusions"]) == (73, 71, 70, 3)
    assert report["exclusion_reasons"] == {"missing_image": 2, "missing_label": 1, "unreadable": 1}
