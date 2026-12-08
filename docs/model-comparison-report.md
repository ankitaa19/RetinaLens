# Model comparison report

Full v2 candidate comparison, same-host selection benchmarks and local trained-model CPU timing are pending. The two measured v2 statistical baselines remain available below.


## Active v2 baselines

| Run | Validation n | QWK | Macro recall | Calibrated ECE |
| --- | ---: | ---: | ---: | ---: |
| Majority grade v2 | 509 | 0.0000 | 0.2000 | 0.01331 |
| Simulated clinical logistic regression v2 | 509 | 0.0074 | 0.1531 | 0.12810 |

Both runs use the v2 training and validation partitions. These results do not establish predictive validity for simulated clinical measurements. The reports are recorded under MLflow experiment `RetinaIQ-v2`.

## Historical v1 runs

These runs bind to the superseded split. Differences from v2 reflect distinct partitions and cannot be attributed as performance improvements.

| Run | Validation n | QWK | Macro recall | Calibrated ECE |
| --- | ---: | ---: | ---: | ---: |
| Majority grade | 475 | 0.0000 | 0.2000 | 0.02392 |
| Simulated clinical logistic regression | 475 | -0.0154 | 0.1933 | 0.08276 |
| MobileNetV3-Small image-only smoke | 20 | 0.0000 | 0.2000 | 0.00016 |
| Enhanced MobileNetV3-Small fusion smoke | 20 | 0.0667 | 0.2500 | 0.04916 |

Image-only and fusion smoke runs recorded CPU p95 forward times of 33.6 ms and 27.2 ms respectively at 96 pixels. The runs have different preprocessing and training paths and do not establish a performance ranking. Smoke results describe the integration exercise and use a deliberately small balanced subset. Their ECE is sensitive to subset composition and has no deployment interpretation.

The full comparison includes MobileNetV3-Small, EfficientNet-B0 and ResNet50 on baseline and enhanced inputs, plus an enhanced multimodal variant per backbone. Benchmarking uses a CPU forward pass, two Torch threads, batch one, five warmups and 20 timed calls. It records median and p95, parameter count, checkpoint bytes, and process high-water memory. Process peak includes training allocations. Compare candidates on the same host and input resolution. The selector imposes a documented 100 ms default p95 academic budget, then ranks by QWK, referable recall, macro recall, ECE and latency. Reviewer judgment must assess the validation recall and abstention trade-off before final evaluation. No final candidate has been selected.
