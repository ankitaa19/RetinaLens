"""Generate a clearly labeled local attribution fixture from a smoke checkpoint."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from retinaiq.explain import explain
from retinaiq.images import decode
from retinaiq.models import load_model
from retinaiq.study import FEATURES


def main(args):
    model, checkpoint = load_model(args.checkpoint)
    if not checkpoint["config"]["smoke"]:
        raise ValueError("This command accepts only smoke-test models")
    torch.set_num_threads(2)
    frame = pd.read_csv(args.manifest)
    row = frame[frame.split == "validation"].iloc[0]
    rgb = decode(args.raw / "train_images" / row.file)
    values = [row[key] for key in FEATURES]
    args.out.mkdir(parents=True, exist_ok=True)
    methods = ["gradcam", "lime"]
    if model.clinical is not None:
        methods += ["shap", "lime-clinical"]
    for method in methods:
        result = explain(model, checkpoint, rgb, values, int(row.diagnosis), method)
        result.update(phase="smoke", version=checkpoint["version"], sample=row.id_code,
                      source_split="validation", target_basis="reference grade")
        (args.out / f"{method}.json").write_text(json.dumps(result, indent=2))
    print(f"Saved {', '.join(methods)} smoke-test explanations in {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/splits.csv"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/smoke-explanations"))
    main(parser.parse_args())
