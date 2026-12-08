"""Fail-fast runtime checks for the private Kaggle execution environment."""
import importlib
import json
import sys


REQUIRED = ("numpy", "pandas", "scipy", "cv2", "sklearn", "torch", "torchvision", "shap", "lime")


def inspect(require_cuda=False):
    versions = {"python": sys.version.split()[0]}
    for name in REQUIRED:
        module = importlib.import_module(name)
        versions[name] = getattr(module, "__version__", "installed")
    torch = importlib.import_module("torch")
    torchvision = importlib.import_module("torchvision")
    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python subprocess. Restart with a Kaggle GPU accelerator.")
    versions.update(cuda=torch.version.cuda, cuda_available=torch.cuda.is_available(),
                    cuda_devices=torch.cuda.device_count(), torchvision=torchvision.__version__)
    return versions


if __name__ == "__main__":
    print(json.dumps(inspect(require_cuda=True), indent=2))
