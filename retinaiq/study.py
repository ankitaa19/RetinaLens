"""APTOS audit, transitive duplicate grouping and simulated covariates."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from retinaiq.images import decode, quality

FEATURES = ["age", "hba1c"]
RANGES = [(18, 100), (3, 18)]
PROVENANCE = "Label-independent simulation keyed by seed and image ID"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def phash(rgb):
    small = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (32, 32))
    low = cv2.dct(small.astype(np.float32))[:8, :8].flatten()[1:]
    return int.from_bytes(np.packbits(low > np.median(low)).tobytes(), "big")


def simulated(sample_id, seed):
    key = hashlib.sha256(f"{seed}:{sample_id}".encode()).digest()[:8]
    rng = np.random.default_rng(int.from_bytes(key, "big"))
    return {
        "age": round(float(np.clip(rng.normal(55, 14), *RANGES[0])), 1)
        if rng.random() >= .04 else None,
        "hba1c": round(float(np.clip(rng.lognormal(np.log(6.8), .23), *RANGES[1])), 2)
        if rng.random() >= .08 else None,
    }


def grouped(rows, radius):
    parent = list(range(len(rows)))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    exact, near = [], []
    for i, right in enumerate(rows):
        for j, left in enumerate(rows[:i]):
            pair = [left["id_code"], right["id_code"]]
            if right["sha256"] == left["sha256"] or right["pixel_sha256"] == left["pixel_sha256"]:
                exact.append(pair)
            elif (right["phash"] ^ left["phash"]).bit_count() <= radius:
                near.append(pair)
            else:
                continue
            parent[root(i)] = root(j)
    for i, row in enumerate(rows):
        row["group"] = rows[root(i)]["id_code"]
    return exact, near


def partition(frame, seed):
    frame = frame.copy()
    folds = list(StratifiedGroupKFold(7, shuffle=True, random_state=seed).split(
        frame, frame.diagnosis, frame.group))
    target = np.bincount(frame.diagnosis, minlength=5) / 7
    ranked = sorted((np.abs(np.bincount(frame.iloc[idx].diagnosis, minlength=5) - target).sum(),
                     n, idx) for n, (_, idx) in enumerate(folds))
    frame["split"] = "train"
    for name, (_, _, idx) in zip(("validation", "test"), ranked[:2]):
        frame.iloc[idx, frame.columns.get_loc("split")] = name
    return frame


def audit(raw, manifests, artifacts, seed, radius):
    manifests.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    csv_path = raw / "train.csv"
    with csv_path.open(newline="") as stream:
        labels = list(csv.DictReader(stream))
    files = {p.stem: p for p in sorted((raw / "train_images").iterdir())
             if p.is_file() and p.suffix.lower() == ".png"}
    counts = Counter(row["id_code"] for row in labels)
    seen = set(counts)
    rows, excluded, checksums = [], [], []
    for label in labels:
        sample, grade = label["id_code"], label["diagnosis"]
        issues = []
        if not re.fullmatch(r"[A-Za-z0-9_-]+", sample or ""):
            issues.append("invalid_identifier")
        if counts[sample] > 1:
            issues.append("duplicate_identifier")
        if sample not in files:
            issues.append("missing_image")
        if grade not in {"0", "1", "2", "3", "4"}:
            issues.append("invalid_label" if grade else "missing_label")
        if issues:
            excluded.append({"id_code": sample, "reasons": issues})
            continue
        rows.append({"id_code": sample, "diagnosis": int(grade)})
    eligible = {row["id_code"]: row for row in rows}
    verified = []
    for sample, path in files.items():
        sha = digest(path)
        checksums.append({"file": path.name, "sha256": sha})
        try:
            rgb = decode(path)
            h, w = rgb.shape[:2]
            if sample in eligible:
                verified.append(dict(**eligible[sample], file=path.name, sha256=sha,
                                     pixel_sha256=hashlib.sha256(memoryview(rgb)).hexdigest(),
                                     phash=phash(rgb), width=w, height=h, aspect_ratio=w/h,
                                     **quality(rgb)))
        except (ValueError, OSError, cv2.error) as error:
            excluded.append({"id_code": sample, "reasons": ["unreadable"], "detail": str(error)})
        if sample not in seen:
            excluded.append({"id_code": sample, "reasons": ["unlabeled_image"]})
    exact, near = grouped(verified, radius)
    frame = partition(pd.DataFrame(verified), seed)
    for name in FEATURES:
        frame[name] = frame.id_code.map(lambda sample: simulated(sample, seed)[name])
    checksum_payload = {"label_sha256": digest(csv_path), "images": checksums}
    encoded = json.dumps(checksum_payload, sort_keys=True).encode()
    (manifests / "checksums.json").write_bytes(encoded)
    frame.to_csv(manifests / "splits.csv", index=False)
    (manifests / "exclusions.json").write_text(json.dumps(excluded, indent=2))
    (manifests / "duplicates.json").write_text(json.dumps({"exact": exact, "near": near}, indent=2))
    numeric = ["width", "height", "aspect_ratio", "brightness", "contrast", "blur",
               "dark_fraction", "clipped_fraction", *FEATURES]
    stats = dict(rows=len(labels), pngs=len(files), eligible=len(frame), exclusions=len(excluded),
                 exclusion_reasons=dict(Counter(reason for item in excluded for reason in item["reasons"])),
                 exact_pairs=len(exact), near_pairs=len(near), groups=int(frame.group.nunique()),
                 seed=seed, phash_radius=radius, dataset_version=hashlib.sha256(encoded).hexdigest(),
                 quality_flags=dict(Counter(flag for flags in frame["flags"] for flag in flags)),
                 class_counts=frame.diagnosis.value_counts().sort_index().to_dict(),
                 splits=pd.crosstab(frame.split, frame.diagnosis).to_dict(orient="index"),
                 summary=frame[numeric].describe().to_dict(),
                 clinical_missing=frame[FEATURES].isna().sum().to_dict(),
                 clinical_correlation=frame[[*FEATURES, "diagnosis"]].corr().to_dict(),
                 clinical_provenance=PROVENANCE, patient_grouping="Unavailable in provided CSV")
    (artifacts / "dataset.json").write_text(json.dumps(stats, indent=2, default=int))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    charts = [("diagnosis", "Severity grade"), *[(key, key.replace("_", " ").title()) for key in numeric]]
    fig, axes = plt.subplots(3, 4, figsize=(15, 9), layout="constrained")
    for (key, title), ax in zip(charts, axes.flat):
        ax.hist(frame[key].dropna(), bins=np.arange(-.5, 5.6) if key == "diagnosis" else 25,
                color="#137c78")
        ax.set_title(title)
        ax.set_ylabel("Images")
    for ax in list(axes.flat)[len(charts):]:
        ax.set_visible(False)
    fig.savefig(artifacts / "dataset-eda.png", dpi=130)
    plt.close(fig)
    print(json.dumps({key: stats[key] for key in (
        "rows", "pngs", "eligible", "exclusions", "exact_pairs", "near_pairs", "splits")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--manifests", type=Path, default=Path("data/manifests"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--radius", type=int, default=6)
    audit(**vars(parser.parse_args()))
