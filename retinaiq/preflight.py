"""Verify the official APTOS input and the selected frozen manifest."""
import argparse
import json
from pathlib import Path

import pandas as pd

from retinaiq.study import digest

V1_SHA = "95ea8ea09486e73620371ff2a4c1274eb0e5e3ee6d525deadfe9977b15886ba6"
V1_COUNTS = {"train": 2626, "validation": 475, "test": 561}
V2_MANIFEST = Path("data/manifests-v2/splits.csv")


def verify(raw, manifest, checksums, full=False):
    """Historical verification entry point retained for the v1 audit."""
    return verify_split(raw, manifest, checksums, V1_SHA, V1_COUNTS, full)


def verify_split(raw, manifest, checksums, split_sha, counts, full=False):
    if digest(manifest) != split_sha:
        raise ValueError("Frozen split checksum mismatch")
    expected = json.loads(checksums.read_text())
    if digest(raw / "train.csv") != expected["label_sha256"]:
        raise ValueError("Official APTOS train.csv checksum mismatch")
    frame = pd.read_csv(manifest, dtype={"id_code": str, "group": str}, keep_default_na=True)
    labels = pd.read_csv(raw / "train.csv", dtype={"id_code": str}).set_index("id_code")["diagnosis"]
    ids = frame.set_index("id_code")["diagnosis"]
    if not ids.index.is_unique or not labels.index.is_unique or not ids.sort_index().equals(labels.sort_index()):
        raise ValueError("Manifest and labels differ")
    folder = raw / "train_images"
    files = {path.name for path in folder.glob("*.png")}
    expected_hashes = {row["file"]: row["sha256"] for row in expected["images"]}
    if files != set(frame.file) or expected_hashes != dict(zip(frame.file, frame.sha256)):
        raise ValueError("Official APTOS filenames or manifest hashes differ")
    if full:
        for name, expected_hash in expected_hashes.items():
            if digest(folder / name) != expected_hash:
                raise ValueError(f"Image digest differs for {name}")
    totals = frame.split.value_counts().to_dict()
    if totals != counts or any(frame.groupby(key).split.nunique().max() != 1
                               for key in ("group", "sha256", "pixel_sha256")):
        raise ValueError("Split sizes or group isolation failed")
    if "quarantine" in counts:
        quarantine = frame.split == "quarantine"
        primary = frame.loc[~quarantine]
        if (primary.groupby("exact_group").diagnosis.nunique().max() != 1
                or primary.groupby("group").diagnosis.nunique().max() != 1
                or not frame.exclusion_reason.notna().equals(quarantine)):
            raise ValueError("Conflict resolution or record accounting failed")
        indexed = frame.set_index("id_code")
        for filename in ("exact-pairs.csv", "verified-near-pairs.csv"):
            pairs = pd.read_csv(manifest.parent / filename, dtype={"left": str, "right": str})
            if any(indexed.at[a, "group"] != indexed.at[b, "group"]
                   for a, b in pairs[["left", "right"]].itertuples(index=False, name=None)):
                raise ValueError(f"Recorded edges differ from manifest groups: {filename}")
    return frame


def approved_policy():
    return json.loads(Path("configs/dataset-v2.json").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--checksums", type=Path, default=Path("data/manifests/checksums.json"))
    parser.add_argument("--version", choices=["v1", "v2"], default="v2")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if args.version == "v1":
        frame = verify(args.raw, args.manifest or Path("data/manifests/splits.csv"), args.checksums, args.full)
    else:
        policy = approved_policy()
        manifest = args.manifest or V2_MANIFEST
        if any(digest(manifest.parent / name) != checksum
               for name, checksum in policy["evidence_sha256"].items()):
            raise ValueError("Frozen v2 evidence checksum mismatch")
        frame = verify_split(args.raw, manifest, args.checksums, policy["manifest_sha"], policy["counts"], args.full)
    print(pd.crosstab(frame.split, frame.diagnosis).to_string())
