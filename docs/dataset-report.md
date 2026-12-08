# Dataset report · frozen v1

Phases 3 and 4 use the frozen v2 manifest without regenerating its partitions. The 79 quarantined records are excluded from training and validation.


The primary experiment uses the [approved v2 split and integrity audit](dataset-integrity-v2.md). This report preserves the earlier v1 counts.

The local APTOS CSV contains only image ID and grade. Patient identifiers, visits and actual clinical covariates are unavailable. Grade values range from 0 to 4. The original 8.0 GiB dataset was read in place. [Official APTOS data](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data)

| Grade | All | Train | Validation | Test |
| --- | ---: | ---: | ---: | ---: |
| 0 | 1,805 | 1,234 | 250 | 321 |
| 1 | 370 | 275 | 46 | 49 |
| 2 | 999 | 751 | 123 | 125 |
| 3 | 193 | 137 | 27 | 29 |
| 4 | 295 | 229 | 29 | 37 |
| Total | 3,662 | 2,626 | 475 | 561 |

The audit found no missing image, unavailable label, invalid label, repeated ID or unreadable PNG. Exclusions total zero. Dimensions range from 474 to 4,288 pixels wide and 358 to 2,848 pixels high. Aspect ratios range from 1.00 to 1.51. The heuristic flagged 430 low-contrast, 140 blur and 15 dark cases. Flag counts may overlap. Grade 0 accounts for 49.3% of all samples and grade 3 for 5.3%.

File and decoded-pixel SHA-256 detected 134 exact pairs. A 63-bit DCT hash and Hamming radius six identified 8,740 additional candidate pairs. These are algorithmic similarities and can include false matches, especially with common fundus borders. Their transitive closure produced 1,570 groups. A fixed seed of 41 produces approximate 71.7%, 13.0% and 15.3% stratified group splits. Group assignments block reuse of identified matches across partitions. Unidentified images from the same patient may still cross partitions.

Artifacts are `artifacts/dataset.json`, `artifacts/dataset-eda.png` and `data/manifests/{checksums,duplicates,exclusions}.json` plus `splits.csv`. Dataset fingerprint is `be7981ab2c79893b24ef7f302f9e1859ea8479dcb5d3a2cc059426baf508853c`.
