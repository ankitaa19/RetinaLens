#!/usr/bin/env python3
"""Export approved image-only weights and compare ONNX logits; never retrains."""
import argparse
import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import torch
from retinaiq.models import load_model
from retinaiq.study import digest


class Logits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        # The approved release is image-only; clinical values do not affect logits.
        return self.model(image, torch.zeros((image.shape[0], 2), dtype=image.dtype, device=image.device))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=Path("artifacts/v2-release/model.pt"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/onnx/resnet-baseline.onnx"))
    parser.add_argument("--samples", type=int, default=8)
    args = parser.parse_args()
    model, checkpoint = load_model(args.weights)
    if checkpoint["config"].get("smoke") or checkpoint["config"].get("multimodal"):
        raise ValueError("only the approved image-only full checkpoint is supported")
    size = checkpoint["config"]["size"]
    generator = torch.Generator().manual_seed(41)
    image = torch.rand((1, 3, size, size), generator=generator)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(Logits(model), (image,), args.out, input_names=["image"], output_names=["logits"], opset_version=17, dynamo=False,
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}})
    onnx.checker.check_model(onnx.load(args.out))
    session = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    image, clinical = torch.rand((args.samples, 3, size, size), generator=generator), torch.zeros((args.samples, 2))
    with torch.inference_mode():
        torch_logits = model(image, clinical).numpy()
    onnx_logits = session.run(["logits"], {"image": image.numpy()})[0]
    max_abs = float(np.max(np.abs(torch_logits - onnx_logits)))
    report = {"schema": "retinalens-onnx-equivalence-v1", "checkpoint_sha256": digest(args.weights), "onnx_sha256": digest(args.out), "samples": args.samples, "opset": 17, "providers": session.get_providers(), "max_abs_logit_difference": max_abs, "predicted_grades_match": bool(np.array_equal(torch_logits.argmax(1), onnx_logits.argmax(1))), "acceptance": {"max_abs_logit_difference": "<= 1e-4", "predicted_grade_match": True, "frozen_calibration_and_policy": "not changed"}, "gradcam": "not supported by ordinary ONNX Runtime inference; retain PyTorch for gradient-based explanations"}
    report["passed"] = max_abs <= 1e-4 and report["predicted_grades_match"]
    args.out.with_suffix(".equivalence.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
