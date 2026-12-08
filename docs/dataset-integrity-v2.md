# RetinaIQ dataset integrity correction

## Scope and decision rule

This phase addresses v1's transitive perceptual grouping and contradictory source grades on exact images. The original APTOS files, grade labels, manifest, baseline results and smoke artifacts are preserved. V2 is a separately versioned study split. Patient identifiers are absent, so the policy provides image-level isolation for recorded edges and cannot establish patient-level isolation.

Exact matching uses SHA-256 of source bytes or SHA-256 of equal-dimension decoded RGB pixels. Exact edges alone define the exact components for the label-conflict decision. A component with more than one source grade is quarantined in its entirety. Any other image connected to it by a corroborated near edge is also quarantined to keep such a component outside the supervised experiment. The quarantine also covers any other corroborated component with mixed grades. Visual review found matching vessel branches and retinal structures in these pairs, including pairs assigned different source grades. No grade was selected or corrected. Source grades remain intact for record accounting.

The investigation compares pHash Hamming radii **0, 2, 4 and 6**. Zero tests identical perceptual hashes, two and four show how early chaining begins, and six reproduces the original search radius. A pHash hit proposes a pair for review. The independent spatial gate normalizes grayscale intensities by the fifth and 95th percentiles of the central patch. It compares the native resize and a bounded translational alignment estimated by phase correlation on fine image detail. Shifts above seven pixels on the 128 × 128 comparison image are ignored. The gate scores local SSIM and agreement of Laplacian detail in the central retinal disk, avoiding reliance on broad brightness, camera frame and borders. A pair passes only with **SSIM at least 0.92** and **detail correlation at least 0.88**. The high conjunctive cutoffs are a conservative engineering choice to require structure and detail agreement, including after small translations. This policy was set before baseline fitting and never ranked by downstream model metrics.

Pairs that pass are treated as corroborated acquisition-similarity edges for splitting. They do not prove same-eye or same-patient identity. Cropping, rotation, camera changes and severe photometric changes can defeat the bounded alignment or the initial pHash search. The conservative screen can miss repeat captures. Manual comparison is illustrative and does not adjudicate disease grades.

## Findings

| pHash radius | Hash-only near candidates | Largest exact + hash component | Spatially corroborated near edges | Largest exact + corroborated component |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 17 | 4 | 10 | 4 |
| 2 | 271 | 40 | 14 | 4 |
| 4 | 1,963 | 155 | 14 | 4 |
| 6 | 8,740 | 1,475 | 14 | 4 |

The largest v1 component included endpoints 46 bits apart. Raising the search radius grew the hash-only graph rapidly while spatial verification added no edges above radius two. The phase retained the radius-six search to screen candidates broadly and used the corroborated graph of **3,523 components** for splitting. At the recorded alignments, thresholding SSIM alone produced the same counts as the combined gate. Detail correlation is an additional check, and the evidence does not show an incremental change in accepted pairs from it at these cutoffs. Smaller components and visually dissimilar rejected pairs support replacing the v1 hash-only graph.

- **Corroborated d=2:** `0243404e8a00` and `3b018e8b7303` share detailed vessel branches and retinal features. SSIM was 0.99710 and detail correlation 0.99931. Source grades 4 and 3 differ.
- **Corroborated d=0:** `772af553b8b7` and `fcc6aa6755e6` share the retinal structures and dark lower-field feature. SSIM was 0.99986 and detail correlation 0.99996.
- **Rejected d=0:** `0abf0c485f66` and `50d8249f7bc9` share broad layout but differ in illumination and fine structure at the verified alignment. SSIM was about 0.490 and detail correlation 0.152. This is an ambiguous case, and separate acquisitions or strong photometric differences cannot be resolved by the available metadata.
- **Rejected d=6:** `475300735b7f` and `4926dea289f8` show different vessel geometry despite a similar orange field and disc location. SSIM was about 0.326 and detail correlation −0.206.

[Local pair-review figure](../artifacts/integrity-v2/pair-review.png) · [Candidate evidence](../artifacts/integrity-v2/candidate-scores.csv)

All **134 exact pairs** matched both file bytes and decoded pixels. All **32 exact label-conflict pairs** were byte-identical, involving **62 unique images in 30 exact components**. No additional pixel-only conflicts were found. The quarantine contains those 62 images, **one** other image linked to an exact-conflict component, and **16** images in **seven** other mixed-grade components corroborated by spatial similarity. Across all 14 corroborated edges, 11 have different source grades. The quarantine manifest records each image ID, grade, v1 partition, exact group, final group and reason. No mixed-grade exact or corroborated component remains in any supervised v2 partition. [Exact pairs](../data/manifests-v2/exact-pairs.csv) · [Corroborated pairs](../data/manifests-v2/verified-near-pairs.csv) · [Quarantine manifest](../data/manifests-v2/quarantine.csv)

## Approved split

| Version and partition | Grade 0 | Grade 1 | Grade 2 | Grade 3 | Grade 4 | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 train | 1,234 | 275 | 751 | 137 | 229 | 2,626 |
| v1 validation | 250 | 46 | 123 | 27 | 29 | 475 |
| v1 test | 321 | 49 | 125 | 29 | 37 | 561 |
| v2 train | 1,289 | 260 | 701 | 116 | 195 | 2,561 |
| v2 validation | 263 | 54 | 130 | 26 | 36 | 509 |
| v2 test | 249 | 46 | 144 | 30 | 44 | 513 |
| v2 quarantine | 4 | 10 | 24 | 21 | 20 | 79 |

V2 has **3,583 eligible images** with 71.5%/14.2%/14.3% allocation. Every grade is represented in every supervised partition. The v2 sum across eligible and quarantine records is 3,662. Seed 41 gives deterministic group assignments. SHA-256 is `02ddfb0b85ebbddf149d1b1eb479928ed484ac40a206d3b8e8474d4cd6f0f25f`. The clinical scaler was refitted on the 2,561 v2 training rows. Age was missing in 110 and HbA1c in 223 of those rows. Simulated features still derive from image ID and seed.

V2 is a new holdout protocol. Its test set contains 365 images formerly in v1 training and 73 formerly in v1 validation, including one image used in a v1 smoke training subset. V1 results and checkpoint weights are incompatible with v2, and v2 training starts fresh from ImageNet initialization. Dataset selection was based on integrity evidence before v2 baselines were run. [Dataset visualizations](../artifacts/integrity-v2/dataset-eda.png) · [Pinned v2 policy](../configs/dataset-v2.json)

## Reproduction

The active DVC pipeline derives v2, renders the audit and fits the two statistical baselines. It uses the original read-only images and pinned v1 inputs.

```sh
export PATH="$PWD/.venv/bin:$PATH"
export MPLCONFIGDIR="$PWD/artifacts/mpl"
export DVC_NO_ANALYTICS=true
dvc repro
python -m retinaiq.preflight --version v2 --raw data/raw --full
PYTHONPATH=. python scripts/package_kaggle.py
```

The retained artifacts are under `data/manifests-v2/` and `artifacts/integrity-v2/`. The pair-review image contains local APTOS thumbnails and stays out of the source package. Historical DVC files are under `artifacts/integrity-v2/dvc-v1.*`. The active policy is pinned in `configs/dataset-v2.json`.

## Regenerated artifacts and verification

- Train-only clinical preprocessing and both v2 statistical baselines were regenerated. The majority baseline recorded QWK **0.0000** and macro recall **0.2000**. The clinical-only logistic baseline recorded QWK **0.0074** and macro recall **0.1531**. Both used 509 v2 validation images.
- DVC reports the v2 pipeline up to date. The two baseline runs are finished in MLflow's `RetinaIQ-v2` experiment. The original runs carry a historical incompatibility tag. The current API filters study reports by split digest and rejects model weights for an incompatible manifest.
- **21 Pytest tests passed.** Ruff passed. A full preflight from the extracted Kaggle ZIP rehashed the official source PNGs, verified all records and checked the group and quarantine invariants. A deliberate v1 manifest submission to the packaged v2 trainer was rejected. The notebook compiles and refers to the v2 manifest for preflight, training, candidate release and evaluation. The live API returned the v2 audit, baseline reports and eligible v2 held-out sample IDs. A live browser check confirmed the existing dashboard displayed the v2 baselines.
- The [v2 notebook](../notebooks/retinaiq-kaggle-v2.ipynb) and [private source archive](../artifacts/kaggle/RetinaIQ-Kaggle-Phase2.1-v2.zip) supersede the v1 Kaggle materials. Archive size is **791,717 bytes** and SHA-256 is `b46b7ae7082ff8260b37358a5cc8c9c5df9460948b25e07b5079fc4aea646dd5`. The archive contains code, pinned protocol and manifest evidence. Raw images, checkpoints and the local review visuals are excluded. [Kaggle execution guide](kaggle-v2.md)

No full local training, held-out model scoring or Kaggle upload was performed during the correction.
