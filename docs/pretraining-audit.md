# RetinaIQ Phase 2 pre-training audit

## Frozen data and split

The preflight independently matched the APTOS CSV labels and filename inventory to the frozen manifest and rehashed all 3,662 local PNGs against the recorded SHA-256 values. The manifest SHA-256 is `95ea8ea09486e73620371ff2a4c1274eb0e5e3ee6d525deadfe9977b15886ba6`. No image ID repeats or crosses a partition. File SHA-256, decoded-pixel SHA-256 and identified duplicate groups each remain within a partition. Recomputing the pair graph from the recorded hashes exactly reproduced the pair manifest and confirmed both endpoints of every edge share a group. The manifest and baseline results were preserved.

| Partition | No DR (0) | Mild (1) | Moderate (2) | Severe (3) | Proliferative (4) | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 1,234 | 275 | 751 | 137 | 229 | 2,626 |
| Validation | 250 | 46 | 123 | 27 | 29 | 475 |
| Held out | 321 | 49 | 125 | 29 | 37 | 561 |
| All | 1,805 | 370 | 999 | 193 | 295 | 3,662 |

### Duplicate findings

- Exact edges match file SHA-256 or decoded-pixel SHA-256. There are **134 exact pairs**, including **32 pairs with conflicting grades**.
- The perceptual method converts the image to grayscale, resizes to a 32 × 32 square, applies a 2D discrete cosine transform and thresholds the 63 low-frequency coefficients in the top-left 8 × 8 block after excluding the DC term. The comparison threshold is Hamming distance ≤6. There are **8,740 additional candidate pairs**, including **1,814 pairs with conflicting grades**.
- There are **1,570 connected components**, including **187 non-singleton duplicate groups** and **1,383 singletons**. **77 groups** contain multiple grades and account for **1,703 images**.
- The largest component, `c7b622ec8104`, contains **1,475 images**, all in training. Its grade counts are 804, 122, 415, 44 and 90. Its maximum hash distance is **46**, versus the direct-edge cutoff of six. This is evidence of excessive transitive grouping and accounts for 56.2% of training. Shared field-of-view, border geometry and tonal structure can contribute to these edges. Split isolation is confirmed for the identified graph. True patient-level isolation remains unverified.
- In the local [pair comparison](../artifacts/pretraining/near-pair-comparisons.png), the distance-zero grade-0 pair has closely aligned large vessels and different illumination, consistent with related captures. The distance-six grade-4/grade-3 pair has a similar overall field but visibly different vessel patterns and retinal detail, illustrating a possible false match. These examples lack patient identifiers or adjudication.
- The primary Kaggle analysis preserves the requested split and source labels. Treat the result as a frozen image-level baseline. A separately versioned sensitivity study could use adjudicated labels and a stricter duplicate method, with all baselines rerun on that alternate split.

Machine-readable results are in [split-audit.json](../artifacts/pretraining/split-audit.json). The comparison image is local and excluded from the Kaggle source ZIP.

## Training implementation review

| Area | Verified code or evidence |
| --- | --- |
| Backbones and fusion | MobileNetV3-Small, EfficientNet-B0 and ResNet50 initialized and performed CPU fixture forwards through the two-input fusion head. Each emits five logits. |
| Pretrained loading | Torchvision `DEFAULT` enums supply ImageNet weights on fresh full runs. Resume loads recorded weights without fetching initialization weights again. Download and CUDA execution require the Kaggle session. |
| Freezing and tuning | The encoder starts frozen and in evaluation mode, preserving its BatchNorm running statistics. Selective tuning enables the encoder's final module, which is the final feature projection for MobileNet and EfficientNet and the final residual stage for ResNet50. Fixture checks verified gradient flags and module modes. |
| Imbalance | Inverse training-frequency class weights feed cross-entropy. Clinical medians and scaling derive only from training rows. Training uses augmentation. Validation and held-out loaders use deterministic transforms. |
| Metrics and optimization | QWK is sklearn quadratic-weighted Cohen kappa using grades 0–4. Recall uses declared class support. Grade ≥2 defines referable disease. AdamW and QWK-driven learning rate reduction are configured. The best epoch prioritizes QWK, referable recall, mean grade 3–4 recall and lower validation loss. |
| Reproducibility and resume | Seed 41, deterministic cuDNN settings and per-epoch seeds govern model and loader randomness. The checkpoint contains current and best weights, optimizer, scheduler, early stopping, history and FP16 scaler state. A fixture verified identical CPU weights after an epoch-boundary restart and verified that training never reads the missing held-out fixture image or fits scaling on its covariates. Different GPU stacks can change numerics. |
| CUDA and timing | The notebook prints CUDA hardware and uses `cuda:0` with optional FP16 autocast, gradient scaling and pinned transfers. Per-epoch timing, cumulative epoch duration and CUDA allocation/reservation peaks are recorded. Local verification used CPU fixtures. |
| Selection and held out | The fixed rules rank full candidates on validation metrics. The winner alone receives validation temperature and threshold fitting. A lock records checkpoint and report hashes, configuration and split. Held-out predictions and exports require the calibrated locked release. |

## Dependency security

The local chain is **DVC 3.63.0 → dvc-data 3.16.12 → diskcache 5.6.3**. The local scan returned duplicate entries for **PYSEC-2026-2447** with aliases **CVE-2025-69872** and **GHSA-w8v5-vhqr-4h9v**. The issue is unsafe deserialization in default cache handling if cache content can be tampered with. The installed `dvc_data/hashfile/cache.py` passes a subclass of the DiskCache disk implementation and sets pickle protocol 4. The state layer instantiates it for cache operations, so the functionality is present when running DVC locally. [NVD advisory](https://nvd.nist.gov/vuln/detail/CVE-2025-69872) · [GitHub advisory](https://github.com/advisories/GHSA-w8v5-vhqr-4h9v)

The package index still lists 5.6.3 as the latest release and the advisory scan lists no fixed version. The Kaggle dependency list omits DVC and DiskCache. Keep local DVC confined to a workspace and cache writable only by the trusted account, avoid importing third-party cache directories, and keep DVC out of served environments when it is unnecessary. Recheck the advisory before accepting an upgrade. [DiskCache release history](https://pypi.org/project/diskcache/#history)

## Readiness

The local suite passed 19 tests, including architecture, resume, selection, calibration and tamper-rejection fixtures. The archive was extracted in a temporary project directory, and preflight and the training CLI loaded from the archive. Full GPU results and hardware measurements require the Kaggle run. The notebook and source archive were prepared locally.
