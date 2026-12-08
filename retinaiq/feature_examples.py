"""Save a local preprocessing comparison from a training-only image."""
import argparse
from pathlib import Path

import cv2
import matplotlib
import pandas as pd

from retinaiq.images import decode, prepare

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main(raw, manifest, out):
    frame = pd.read_csv(manifest)
    row = frame.loc[frame.split == "train"].iloc[0]
    original = decode(raw / "train_images" / row.file)
    baseline, _ = prepare(original, 224)
    enhanced, _ = prepare(original, 224, True)
    augmented = cv2.flip(enhanced, 1)
    matrix = cv2.getRotationMatrix2D((112, 112), 10, 1)
    augmented = cv2.warpAffine(augmented, matrix, (224, 224), borderMode=cv2.BORDER_REFLECT_101)
    augmented = cv2.convertScaleAbs(augmented, alpha=1.1)
    fig, axes = plt.subplots(1, 4, figsize=(12, 4), layout="constrained")
    for axis, image, title in zip(axes, (original, baseline, enhanced, augmented),
                                  ("Original", "Resize", "Crop and CLAHE", "Training augmentation")):
        axis.imshow(image)
        axis.set_title(title)
        axis.axis("off")
    fig.savefig(out, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/splits.csv"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/preprocessing.png"))
    main(**vars(parser.parse_args()))
