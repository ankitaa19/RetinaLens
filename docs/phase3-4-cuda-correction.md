# Phase 3–4 CUDA correction

## Finding and correction

The Kaggle smoke failure was caused by calling `torch.cuda.reset_peak_memory_stats` with an unindexed `torch.device("cuda")` in the training subprocess. Although the notebook had already exercised `cuda:0`, subprocess state must be treated independently. The Kaggle PyTorch build rejected that memory-statistics argument as an invalid device.

Training now resolves `cuda:0`, validates it against the visible device count, calls `torch.cuda.set_device(0)`, performs a one-element CUDA allocation, synchronizes, and only then resets and queries peak statistics using integer device index `0`. Model, loss weights and batches use the same resolved `torch.device("cuda", 0)`. CPU and Apple MPS remain supported. FP16 AMP is rejected outside CUDA rather than silently changing precision.

The smoke mode still performs a pretrained-model forward pass, cross-entropy loss, backward pass, optimizer update, validation, checkpoint write and validation report. It is not an import check. Interrupted full candidates retain optimizer, scheduler, AMP scaler, best weights, epoch-boundary RNG protocol and validation evidence. Checkpoints and reports are written through temporary files then atomically replaced.

## Dependency review

The supplied Kaggle evidence reports PyTorch 2.11.0+cu130, Torchvision 0.26.0+cu130 and CUDA 13.0. `requirements-kaggle.txt` intentionally does not install Torch or Torchvision, so it must not replace Kaggle's CUDA pair. It pins NumPy 2.2.6, Pandas 2.2.3, SciPy 1.15.3, OpenCV 4.12.0.88, scikit-learn 1.7.1, SHAP 0.48.0 and LIME 0.2.0.1. Any unrelated warning from preinstalled packages is not a RetinaIQ failure unless the notebook's executable import check fails.

`python -m retinaiq.environment` imports every required runtime package from the training subprocess and records its versions, CUDA visibility and device count. It runs after dependency installation and before preflight. On this local CPU-only host it correctly fails its CUDA requirement. That result is expected and is not GPU execution evidence.

## Kaggle execution

Import the refreshed notebook and source ZIP, run `MODE="preflight"`, then `MODE="smoke"`. Do not start `MODE="train"` until the smoke ZIP contains `model.pt`, `resume.pt` and `validation.json`. Run one candidate or a fixed contiguous candidate batch per invocation. The notebook automatically resumes a matching interrupted candidate and archives session artifacts in a `finally` block. It uses `cuda:0` deliberately. The second T4 is left idle because data-parallel training would need a separately validated sampler, metric aggregation, checkpoint protocol and reproducibility policy.

The frozen v2 data remain 2,561 training, 509 validation, 513 held-out test and 79 quarantined records. Patient-level isolation is unverified. Candidate selection, release locking and explicit held-out confirmation are unchanged.

## Verification scope

The CUDA ordering test uses mocks to verify that device selection, allocation probe and synchronization occur before peak-memory reset. CPU tests exercise training, recovery, release locking, API attribution and artifact security. Actual CUDA allocation, AMP behavior, GPU memory and full candidate metrics require the supplied Kaggle environment and are not claimed here.
