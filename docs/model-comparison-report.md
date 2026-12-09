# Model comparison report

All nine CNN candidates used the frozen v2 validation split. The selection lock
chose **ResNet50 Baseline** before held-out evaluation, using the published
eligibility and validation-ranking policy. Values below are validation-only.

| Candidate | QWK | Macro recall | Referable recall | Macro F1 | CPU p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| MobileNetV3-Small Baseline | 0.8283 | 0.6643 | 0.7448 | 0.6172 | 32.43 |
| MobileNetV3-Small Enhanced | 0.8185 | 0.6532 | 0.7344 | 0.5993 | 32.20 |
| MobileNetV3-Small Multimodal | 0.8295 | 0.6665 | 0.7500 | 0.6198 | 31.27 |
| EfficientNet-B0 Baseline | 0.8506 | 0.6509 | 0.7604 | 0.6291 | 94.21 |
| EfficientNet-B0 Enhanced | 0.8507 | 0.6655 | 0.8021 | 0.6625 | 95.43 |
| EfficientNet-B0 Multimodal | 0.8444 | 0.6255 | 0.8021 | 0.6284 | 95.69 |
| ResNet50 Baseline | **0.9034** | **0.6945** | **0.9010** | **0.6851** | **23.81** |
| ResNet50 Enhanced | 0.8647 | 0.6466 | 0.7917 | 0.6654 | 24.96 |
| ResNet50 Multimodal | 0.8677 | 0.6730 | 0.8958 | 0.6711 | 23.99 |

The majority baseline had QWK 0.0000 and macro recall 0.2000. The simulated
clinical logistic baseline had QWK 0.0074 and macro recall 0.1531. Simulated
age and HbA1c do not establish real clinical utility. Enhanced preprocessing
and multimodal fusion were tested rather than assumed to help; neither
outperformed the selected baseline under the frozen policy. The selected
candidate's validation calibration was ECE 0.0391 and Brier 0.2462. Candidate
held-out results are intentionally not shown: only the locked selected candidate
received a held-out evaluation.
