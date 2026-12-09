"""Run a separate, repeatable local CPU forward-pass benchmark on imported weights."""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from retinaiq.models import load_model
from retinaiq.study import digest
from retinaiq.train import cpu_description


def run(weights, out, warmup=20, timed=100, threads=2):
    weights, out = Path(weights), Path(out)
    model, checkpoint = load_model(weights)
    if checkpoint["config"].get("smoke"):
        raise ValueError("A full calibrated checkpoint is required")
    config = checkpoint["config"]
    torch.set_num_threads(threads)
    model.eval()
    image = torch.zeros(1, 3, config["size"], config["size"])
    clinical = torch.zeros(1, 2)
    with torch.inference_mode():
        for _ in range(warmup):
            model(image, clinical)
        durations = []
        for _ in range(timed):
            start = time.perf_counter()
            model(image, clinical)
            durations.append((time.perf_counter() - start) * 1000)
    report = dict(schema="retinalens-cpu-forward-benchmark-v1", checkpoint_sha256=digest(weights),
                  version=checkpoint.get("version"), parameters=sum(item.numel() for item in model.parameters()),
                  model_bytes=weights.stat().st_size, device="cpu", cpu=cpu_description(), host=platform.platform(),
                  torch=str(torch.__version__), threads=threads, batch=1, size=config["size"], warmup=warmup,
                  timed=timed, scope="model forward pass only, excludes image decoding, preprocessing, network and API overhead",
                  median_ms=float(np.median(durations)), p95_ms=float(np.quantile(durations, .95)),
                  p99_ms=float(np.quantile(durations, .99)), min_ms=float(np.min(durations)), max_ms=float(np.max(durations)))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=Path("artifacts/v2-release/model.pt"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/v2-release/local-cpu-benchmark-100.json"))
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--timed", type=int, default=100)
    parser.add_argument("--threads", type=int, default=2)
    run(**vars(parser.parse_args()))
