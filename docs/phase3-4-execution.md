# RetinaIQ Phases 3 and 4 · GPU handoff

Read the [CUDA correction and dependency review](phase3-4-cuda-correction.md) before rerunning the Kaggle smoke test.

## Status

**Full GPU training and held-out evaluation are pending.** The local workspace has no authorized Kaggle runtime, configured Kaggle credential, CUDA device, or downloaded results archive. No paid service, upload, full local training, or held-out prediction was started. The existing approved v2 manifest remains unchanged. It accounts for 2,561 training, 509 validation, 513 test and 79 quarantined records.

The only measured v2 model results available are statistical validation baselines. CNN duration, candidate metrics, model selection, temperature, locked thresholds, held-out metrics and hardware comparisons require the private GPU run and return of its artifacts.

## Files to use

- [Kaggle notebook](../notebooks/retinaiq-kaggle-v2.ipynb)
- [Phase 3–4 private source ZIP](../artifacts/kaggle/RetinaIQ-Kaggle-Phase3-4-v2.zip)
- [ZIP checksum](../artifacts/kaggle/RetinaIQ-Kaggle-Phase3-4-v2.zip.sha256)
- [Pinned v2 dataset policy](../configs/dataset-v2.json) and [candidate selection policy](../configs/kaggle-selection.json)

The refreshed archive packages the current training and release code with the same approved data split. The previous Phase 2.1 ZIP is preserved as a historical artifact. Use the new ZIP with the current notebook. Torch and Torchvision are supplied by the Kaggle runtime. The notebook probes CUDA forward/backward execution before training. A separate smoke run fetches the MobileNet pretrained checkpoint with Torchvision hash verification. Actual Kaggle dependency compatibility and active GPU memory remain to be confirmed there. Local HTTP header requests returned 200 for all three official pretrained weight URLs. [MobileNet weights](https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth) · [EfficientNet weights](https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth) · [ResNet weights](https://download.pytorch.org/models/resnet50-11ad3fa6.pth)

## 1. Create the private run

1. Import `/Users/ankitalokhande/Desktop/RetinaIQ/notebooks/retinaiq-kaggle-v2.ipynb` into a private Kaggle notebook. Accept the official APTOS competition rules and attach **APTOS 2019 Blindness Detection** through **Add Input → Competitions**. [Official competition input](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data)
2. Upload `/Users/ankitalokhande/Desktop/RetinaIQ/artifacts/kaggle/RetinaIQ-Kaggle-Phase3-4-v2.zip` to your own private Kaggle Dataset. Attach that source input to the notebook. Keep notebook, input and outputs private. The mounted official competition input supplies retinal images.
3. Select an available free GPU accelerator and allow Internet for dependencies and ImageNet weights. Start with `MODE = "preflight"` and `FULL_FILE_VERIFICATION = True`. Run the notebook. Confirm GPU name, CUDA probe and the exact v2 split counts. [Kaggle notebook settings and outputs](https://www.kaggle.com/docs/notebooks)
4. Set `MODE = "smoke"` and run the training cell. Confirm the displayed epoch completes and save `/kaggle/working/RetinaIQ-v2-gpu-smoke.zip`. The one-epoch smoke run is stored under `artifacts/gpu-smoke` and excluded from selection.

## 2. Train all nine candidates

Set `MODE = "train"`, `FIRST_CANDIDATE = 0`, `CANDIDATE_COUNT = 1`, `SESSION_EPOCHS = 2`, `BATCH = 24`, `WORKERS = 2` and `AMP = True`. The preset uses 224 × 224, two frozen epochs, selective fine-tuning, validation-based early stopping and an initial maximum of eight epochs. Candidate order is MobileNetV3-Small, EfficientNet-B0 and ResNet50, each with baseline image-only, enhanced image-only and enhanced multimodal settings. Change the zero-based candidate index after completion, or increase the count for sequential execution.

Download `/kaggle/working/RetinaIQ-v2-session.zip` after each chunk. In the active session, rerun the training cell to continue. In a fresh session, attach the previous private output or a private recovery dataset containing the session ZIP, set `RECOVERY` to its mounted path, and use the original candidate index, batch, worker and AMP settings. Recovery verifies the split and configuration, then resumes from the last complete epoch. Keep the ZIP even after a candidate finishes.

Use recorded training/validation losses, QWK and recall to judge whether the initial budget was adequate. If an OOM forces a smaller batch, record candidate, old/new batch, hardware and the failed attempt. Start an incompatible configuration in a fresh workspace rather than resuming with a different batch. Document any justified longer-budget comparison before release and preserve the initial runs separately. Compare matched budgets and settings where feasible. The report CSV/JSON retains the actual configuration, benchmark, epoch count, GPU memory and timing for each completed candidate. An unsuccessful or paused run has no finished `validation.json` and cannot be selected.

## 3. Lock on validation, then confirm held-out evaluation

After all nine candidates finish, set `MODE = "release"`, leave `ALLOW_HELDOUT = False`, and run the release cell. Each candidate is benchmarked on the same Kaggle CPU before applying the existing **100 ms p95 forward-pass** eligibility budget. Selection then uses QWK, referable recall, mean grade 3–4 recall, macro recall and latency. Calibration uses only the winner's 509 validation examples. Review the selected architecture, benchmark conditions, validation quality/abstention, report and SHA-256 printed for `artifacts/v2-release/selection-lock.json`.

Only after reviewing that lock, paste its SHA-256 into `CONFIRMED_LOCK_SHA256`, set `ALLOW_HELDOUT = True`, and rerun the release cell. The lock binds the checkpoint, preprocessing configuration, temperature, confidence and quality rules, grade-based referral cutoff and CPU evaluation settings. Performance uses all 513 held-out records. Review statistics include accepted errors and diseased abstentions. No full-model explainability is requested in this phase.

Download `/kaggle/working/RetinaIQ-trained.zip` after the held-out run. It contains one selected checkpoint, nine candidate training/validation reports, calibration and held-out prediction records, figures, confusion matrices in metric JSON, benchmark results, the release lock and individual SHA-256 checksums. Keep these probability records and APTOS identifiers private.

## 4. Return the archive for verified local import

Save the output as `/Users/ankitalokhande/Downloads/RetinaIQ-trained.zip` and share that path for local verification. The import command is:

```sh
cd /Users/ankitalokhande/Desktop/RetinaIQ
.venv/bin/python -m retinaiq.trained_bundle import "$HOME/Downloads/RetinaIQ-trained.zip"
```

Import checks the ZIP contents, artifact hashes, manifest, compatible release lock and exact test-row inventory. It performs one genuine local CPU inference on a validation image, checks normalized probabilities and records a separate local CPU benchmark in `artifacts/v2-release/local-cpu-verification.json`. The existing evaluation and comparison endpoints read the imported reports. The command does not activate the model for deployment. Report Kaggle CPU and Mac CPU timing separately.
