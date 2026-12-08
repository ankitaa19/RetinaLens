# RetinaIQ Phase 2.1 · Train on the approved v2 split

The [Phases 3–4 execution guide](phase3-4-execution.md) supersedes the Phase 2.1 archive and release instructions below. It uses the same approved dataset.

## Files on the Mac

- Notebook [retinaiq-kaggle-v2.ipynb](../notebooks/retinaiq-kaggle-v2.ipynb) at `/Users/ankitalokhande/Desktop/RetinaIQ/notebooks/retinaiq-kaggle-v2.ipynb`
- Private source ZIP [RetinaIQ-Kaggle-Phase2.1-v2.zip](../artifacts/kaggle/RetinaIQ-Kaggle-Phase2.1-v2.zip) at `/Users/ankitalokhande/Desktop/RetinaIQ/artifacts/kaggle/RetinaIQ-Kaggle-Phase2.1-v2.zip`
- Checksum [RetinaIQ-Kaggle-Phase2.1-v2.zip.sha256](../artifacts/kaggle/RetinaIQ-Kaggle-Phase2.1-v2.zip.sha256)
- Fixed policy [kaggle-selection.json](../configs/kaggle-selection.json) and training defaults [kaggle.json](../configs/kaggle.json)

The source ZIP includes the approved v2 manifest, simulated age/HbA1c, quarantine record, duplicate evidence and the official image checksums. Use v2 recovery artifacts exclusively. The archive has no retinal image files, checkpoints, raw table copy, logs or credentials. Upload this archive as a private source input only.

## Set up

1. Sign in to Kaggle. Open APTOS 2019 Blindness Detection and accept the competition rules so the official input is available. [APTOS competition data](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data)
2. Create a new private notebook under **Code**. Use the notebook editor's **File → Import Notebook** option to select `retinaiq-kaggle-v2.ipynb` from the Mac. Confirm notebook visibility is private in its sharing settings.
3. In the notebook, choose **Add Input**, open **Competitions**, search **APTOS 2019 Blindness Detection** and attach it. The notebook looks under `/kaggle/input` for a root containing `train.csv` and `train_images/`. Use Kaggle's official copy.
4. In **Datasets → New Dataset**, upload `RetinaIQ-Kaggle-Phase2.1-v2.zip` and keep the dataset **Private**. Name it `retinaiq-phase21-v2-source`, create it, then use **Add Input → Your Datasets** from the notebook to attach that private dataset. The code handles the ZIP or an extracted source layout. [Kaggle Datasets documentation](https://www.kaggle.com/docs/datasets)
5. In notebook **Settings → Accelerator**, select an available GPU such as T4. The training code uses the first GPU if Kaggle provisions two. Enable Internet for the pinned packages and Torchvision ImageNet checkpoint downloads. If those settings are unavailable, resolve account access before starting the full runs. Keep the notebook and outputs private. [Kaggle Notebooks documentation](https://www.kaggle.com/docs/notebooks)

## Preflight and training

6. Run all cells with `MODE = "preflight"`. Confirm the detected CUDA GPU, 2,561 training / 509 validation / 513 held out / 79 quarantine counts and successful hashes. Keep `FULL_FILE_VERIFICATION = True` for the first run and whenever the competition input changes. On later sessions pinned to the same input, setting it to `False` still checks the label file, full image inventory and split hash.
7. To verify GPU integration, set `MODE = "smoke"` and run. The one-epoch smoke output is `/kaggle/working/RetinaIQ/artifacts/gpu-smoke/`. Smoke runs are separate from selection.
8. For full training, set `MODE = "train"`, `FIRST_CANDIDATE = 0`, `CANDIDATE_COUNT = 1`, and `SESSION_EPOCHS = 2`. Restart the notebook run with these settings. The first result directory is `/kaggle/working/RetinaIQ/artifacts/runs/mobile-baseline/`. Each epoch prints loss, QWK, macro recall, referable recall, grade 3–4 recall and duration. Kaggle's session monitor shows GPU utilization and quota.
9. Repeat the training cell on the active session to advance another two epochs. After the candidate completes, set `FIRST_CANDIDATE` to the next zero-based index from 0 to 8. Order is MobileNet, EfficientNet and ResNet, each with baseline image-only, enhanced image-only and enhanced multimodal variants. If quota permits, set `FIRST_CANDIDATE = 0`, `CANDIDATE_COUNT = 9`, `SESSION_EPOCHS = 8` for sequential execution in one run. Completed candidates are skipped.

### Checkpoint recovery

- Every completed epoch replaces the candidate's `resume.pt` atomically. Completed candidates also have `model.pt`, `validation-logits.npz` and `validation.json`. A paused candidate's best weights are inside `resume.pt`.
- After each chunk, use Kaggle's Files or Output panel to download `/kaggle/working/RetinaIQ-v2-session.zip` while the session is accessible. Keep that local file for recovery. A saved notebook output can also be attached as an input. **Save & Run All** starts a fresh session, so configure recovery before using it to continue. [Kaggle Notebook output and saving documentation](https://www.kaggle.com/docs/notebooks)
- To restore in a fresh session, upload the session ZIP as a separate private dataset or attach the prior private notebook output. Copy its full mounted path into `RECOVERY`, for example `/kaggle/input/retinaiq-recovery/RetinaIQ-v2-session.zip` or the previous notebook's `RetinaIQ/artifacts` directory. Restore using the same `BATCH`, `WORKERS`, `AMP` and candidate index. The notebook automatically passes `--resume`. An interrupted partial epoch is replayed from the last saved epoch.
- On an out-of-memory error before the first saved epoch, lower `BATCH` to 16 or 12 and retry. Once a run has a checkpoint, its configuration is locked. Either restore with its original settings on capable hardware or start that candidate from scratch in a fresh workspace without importing its incompatible state.

## Select, calibrate and download

10. After all nine candidates have validation reports, set `MODE = "release"` and `ALLOW_HELDOUT = False`. The notebook rebenchmarks every model on the same CPU and applies a fixed 100 ms p95 forward-pass budget at batch one. It ranks eligible models by validation QWK, referable recall, mean grade 3–4 recall, macro recall, latency and version name for exact ties. A budget miss leaves selection pending. The winner alone receives temperature and threshold fitting on the frozen validation data, and the notebook writes `artifacts/v2-release/{model.pt,validation.json,selection-lock.json}`.
11. Review the selected version, its validation metrics and the comparison in `selection-lock.json`. Set `ALLOW_HELDOUT = True` and rerun the release cell. It writes `artifacts/final/evaluation.json`, `predictions.csv`, `evaluation.png`, `errors.json` and representative explanation JSON files. Download `/kaggle/working/RetinaIQ-v2-trained.zip` from the private Output panel. Download `RetinaIQ-v2-session.zip` separately if you need optimizer and resume states.
12. Assuming the ZIP downloaded to Downloads, run this from the Mac:

```sh
cd /Users/ankitalokhande/Desktop/RetinaIQ
unzip -t "$HOME/Downloads/RetinaIQ-v2-trained.zip"
unzip -n "$HOME/Downloads/RetinaIQ-v2-trained.zip" -d "$PWD"
shasum -a 256 artifacts/v2-release/model.pt
```

Compare the printed hash with `checkpoint_sha` in `artifacts/v2-release/selection-lock.json`. The dashboard can read `artifacts/selection.json`, `artifacts/runs/` and `artifacts/final/`. After academic evidence review, stop the old local API and start it with the released file. This is a local academic demonstration.

```sh
RETINA_MODEL="$PWD/artifacts/v2-release/model.pt" scripts/api.sh
```

Held-out CSVs and explanation files include APTOS image IDs, grades and, for some explanations, derived retinal visuals. Keep the trained ZIP and these outputs private under the competition's terms.

## Recommended settings and estimates

Start at 224 × 224, batch 24, two loader workers, single GPU, FP16 training, eight maximum epochs, two frozen epochs and patience three. Chunking at two epochs reduces reliance on one uninterrupted session. If resources are constrained use one candidate at a time. The preset assumes a GPU with about 16 GiB VRAM. A planning estimate is **3–10 GiB GPU memory**, **2–7 minutes per epoch**, **16–56 minutes per candidate at eight epochs**, and **roughly 2.4–8.4 hours for nine maximum-length runs**. These estimates exclude initial installation, verification and final explanations. Kaggle disk I/O, GPU model and early stopping can materially change timing. Allow around **4 GiB** of writable space for checkpoints, archived copies and working files in addition to the mounted competition dataset. Use the actual notebook logs for quota planning after the first run.
