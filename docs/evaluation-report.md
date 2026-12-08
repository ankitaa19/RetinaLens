# Evaluation report

Phase 4 is pending. The v2 release lock, selected-model calibration and held-out result require the private GPU run. See [calibration and review](calibration.md).


V2 validation metrics and calibration records are available for two statistical baselines. The v1 smoke runs are incompatible historical artifacts. The v2 held-out test set contains 513 images, including 218 with grade ≥2. It has been reserved for evaluation after selection. See [model comparison](model-comparison-report.md) for measured validation results.

The evaluator records a five-by-five confusion matrix, per-class precision and recall, support counts, macro recall and F1, accuracy and balanced accuracy, QWK, referable recall and specificity with denominators, referable ROC-AUC, NLL, Brier score and ECE. A group bootstrap estimates a 95% QWK interval. Its grouping approximates dependence through image similarity and lacks patient identity.

Temperature scaling minimizes validation NLL and leaves class order unchanged. The confidence threshold targets at least 75% validation confidence coverage while maximizing accepted-set accuracy. Quality flags independently trigger abstention, so joint runtime coverage can be lower. A fixed confidence threshold is an academic operating point. Its sensitivity and workload implications require review, including disease among abstentions. The evaluator plots reliability, confidence histograms and confusion.
