# Final held-out evaluation report

This is a read-only synthesis of the locked one-time held-out evaluation of the
selected `resnet-baseline` model, based on `artifacts/final/evaluation.json`,
`predictions.csv`, `errors.json`, and the release lock. It is not a new
evaluation run.

The held-out partition contains 513 records. Accuracy was **0.8441**, quadratic
weighted kappa (QWK) **0.9072**, macro recall **0.7294**, macro F1 **0.7243**,
and weighted F1 **0.8449**. The group-bootstrap 95% QWK interval was
**[0.8751, 0.9357]**. Referable-DR recall was **0.9128** (199/218) and
specificity **0.9763**. Severe-grade recall was **0.6892** (grade 3) and
grade-4 recall was **0.5000**. These are research measurements, not clinical
validation.

| Measure | Calibrated held-out result |
| --- | ---: |
| Referable ROC-AUC | 0.9884 |
| Macro one-vs-rest ROC-AUC | 0.9469 |
| Brier score | 0.2435 |
| Expected calibration error | 0.0511 |
| Negative log likelihood | 0.4654 |
| Coverage after fixed confidence/quality gates | 0.7700 |
| Abstention rate | 0.2300 |

The confusion matrix (rows actual, columns predicted; grades 0–4) is
`[[243,6,0,0,0],[5,34,6,0,1],[1,15,115,12,1],[0,0,10,19,1],[1,2,10,9,22]]`.
The exact evidence is retained in `artifacts/final`; CSV probability rounding
causes only immaterial floating-point differences on recalculation.

There were 118 abstentions/review requests: 76 quality-related and 48
confidence-related (categories can overlap). Among accepted cases, 47 were
incorrect and 12 referable cases were missed. The error inventory records 32
severe underestimates, 19 false negatives, 16 large-grade errors, and 16
overconfident errors. The test set was not used for candidate selection,
calibration, threshold tuning, or further model changes. Duplicate grouping
reduces image leakage, but patient-level isolation cannot be guaranteed.
