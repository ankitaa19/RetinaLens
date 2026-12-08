"""Render local evidence and split charts for the v2 artifact bundle."""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from retinaiq.images import decode

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from retinaiq.images import prepare  # noqa: E402


def main(manifests, raw, out):
    frame = pd.read_csv(manifests / "splits.csv", dtype={"id_code": str})
    audit = json.loads((manifests / "audit.json").read_text())
    kept = frame[frame.split != "quarantine"]
    stats = dict(audit, pngs=len(frame), exclusions=len(frame)-len(kept), near_pairs=audit["threshold_scan"]["6"]["verified"]["near_edges"],
                 groups=int(kept.group.nunique()), phash_radius=6, dataset_version="v2",
                 class_counts=kept.diagnosis.value_counts().sort_index().to_dict(),
                 clinical_missing=kept[["age", "hba1c"]].isna().sum().to_dict(),
                 clinical_correlation=kept[["age", "hba1c", "diagnosis"]].corr().to_dict(),
                 clinical_provenance="Label-independent simulation from image ID and seed; inherited from v1",
                 patient_grouping="Unavailable in source CSV")
    (out / "dataset.json").write_text(json.dumps(stats, indent=2))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for axis, split in zip(axes.flat, ("train", "validation", "test", "quarantine")):
        left = np.arange(5)
        a = audit["v1_distribution"].get(split, {})
        b = audit["splits"][split]
        axis.bar(left-.19, [a.get(str(i), 0) for i in left], width=.38, color="#8a9aab", label="v1")
        axis.bar(left+.19, [b.get(str(i), 0) for i in left], width=.38, color="#137c78", label="v2")
        axis.set(title=split.capitalize(), xlabel="Source diagnosis grade", ylabel="Images", xticks=left)
        axis.legend()
    fig.savefig(out / "dataset-eda.png", dpi=130)
    plt.close(fig)
    candidates = pd.read_csv(out / "candidate-scores.csv", dtype={"left": str, "right": str})
    verified = candidates[candidates.accepted].sort_values("ssim")
    rejected = candidates[~candidates.accepted]
    picked = pd.concat([verified.head(1), verified.tail(1),
                        rejected[rejected.distance == 0].sort_values("ssim", ascending=False).head(1),
                        rejected[rejected.distance == 6].sort_values("gradient_correlation").head(1)])
    picked.to_csv(out / "representative-pairs.csv", index=False)
    by_id = frame.set_index("id_code")
    fig, axes = plt.subplots(len(picked), 2, figsize=(8, 3*len(picked)), layout="constrained")
    for row, panels in zip(picked.itertuples(), axes):
        for sample, panel in zip((row.left, row.right), panels):
            with Image.open(raw / "train_images" / by_id.at[sample, "file"]) as image:
                image.thumbnail((480, 480))
                panel.imshow(image)
            status = "Verified" if row.accepted else "Rejected"
            panel.set_title(f"{status} · {sample} · d={row.distance}\nSSIM {row.ssim:.3f} · detail r {row.gradient_correlation:.3f}")
            panel.axis("off")
    fig.savefig(out / "pair-review.png", dpi=120)
    plt.close(fig)
    first = kept[kept.split == "train"].iloc[0]
    rgb = decode(raw / "train_images" / first.file)
    fig, axes = plt.subplots(1, 3, figsize=(9, 4), layout="constrained")
    for axis, name, image in zip(axes, ("Original", "Resize", "Crop and CLAHE"),
                                 (rgb, prepare(rgb, 224)[0], prepare(rgb, 224, True)[0])):
        axis.imshow(image)
        axis.set_title(name)
        axis.axis("off")
    fig.savefig(out / "preprocessing.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifests", type=Path, default=Path("data/manifests-v2"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/integrity-v2"))
    main(**vars(parser.parse_args()))
