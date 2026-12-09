# Final scientific and evidence audit

Audit date: 2026-12-09. Scope: offline integrity and consistency checks of the
imported private trained bundle. No inference was run on the held-out split.

## Integrity and provenance

`RetinaIQ-trained.zip` SHA-256 is
`b7100aeebcf986451a85ed791df7a56f15fbf1e72880f102bca318f6a21d81d3`.
The ZIP passed its structural test and its embedded checksum manifest contains
94 files. The selected checkpoint SHA-256 is
`6cda67f096265e606f7b430d40ebb684d66413da53b859f3f365a415034a6937`; it
matches the selection lock and held-out evaluation provenance. The selection
lock SHA-256 is
`16cafd962c70d6387ef3e11197feec68fdd871358f91e42976daaa8562e6f24c`.

Recalculation from the saved 513-row prediction CSV agreed with the evaluation
report for accuracy, QWK, F1, recall, calibration, ROC-AUC and operating-point
metrics within normal CSV floating-point serialization tolerance. Validation
and held-out evidence are kept distinct in the reports and interface.

## Explanation reconciliation

The primary summary's `selected_cases: 0` is not a claim that there are no
primary explanations. It denotes zero selected-model SHAP cases: the selected
ResNet50 Baseline is image-only. The locked primary pack contains eight
precommitted error cases and eight separately documented correct-reference
cases, each with Grad-CAM and image LIME. All 16 map to valid held-out samples.

The supplementary pack contains eight **validation** cases from the distinct
`resnet-multimodal` candidate, with Grad-CAM, image LIME, clinical LIME and
clinical SHAP. Its simulated clinical features must not be attributed to the
selected model. A corrected provenance-facing layer is provided by
`artifacts/final/scientific-audit.json` and the application endpoint
`/explanations/supplementary`; original locked summaries were preserved.

## Limitations requiring disclosure

1. Patient-level isolation cannot be guaranteed because APTOS patient IDs are unavailable.
2. Grade-4 recall is 0.5000 and severe underestimation exists; the product is not autonomous diagnosis.
3. APTOS-only retrospective evidence does not establish external, prospective, fairness, camera, or regulatory validity.
4. Age and HbA1c are simulated in the supplementary experiment and do not establish clinical benefit.
5. Grad-CAM/LIME show model attribution, not lesions or medical causation; unavailable attention maps are explicitly unavailable.
