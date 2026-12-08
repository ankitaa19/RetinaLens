# Model training report

Phase 3 status is pending. There is no completed full v2 CNN candidate or measured GPU duration. Follow the [private GPU handoff](phase3-4-execution.md).


Local execution completed one CPU MobileNetV3-Small smoke epoch at 96 pixels and batch four with 20 training and 20 validation samples. The run used random initialization. Training loss was 1.609889 and validation loss was 1.609495. Model and resume state are in `artifacts/runs/smoke-mobile`. A second run used the same smoke protocol with enhanced inputs and the fusion branch. Its training loss was 1.609764 and validation loss was 1.611328. Its local directory is `artifacts/runs/smoke-multimodal`. Both baseline experiments used the full 2,626 training and 475 validation images. Full CNN runs remain pending.

The full configuration uses resolution 224, batch 12, ImageNet initialization, up to 16 epochs and three frozen-backbone epochs. Selective fine-tuning enables the final feature block. AdamW is the default, with SGD available. Weighted cross-entropy uses training class counts. An optional cumulative class probability penalty introduces ordinal distance. It can be enabled with `--ordinal-weight 0.2` for an explicit ablation. Early stopping uses validation QWK with loss as tie-breaker. ReduceLROnPlateau tracks QWK. The resume file persists optimizer, scheduler, epoch, history and best score. Checkpoints bind the config and manifest digest, and the final model records training-fitted scaling and validation calibration. Runtime chooses CUDA, MPS or CPU.
