# Error analysis report

This analysis uses the locked held-out error inventory and does not tune the
model. It records 19 false negatives, 7 false positives, 64 adjacent-grade
errors, 16 large-grade errors, 32 severe underestimates, 76 poor-quality flags,
48 low-confidence cases, 16 overconfident errors, and 23 samples outside the
training quality range. Categories overlap.

The most consequential pattern is underestimation of advanced disease: grade-3
recall is 0.6892 and grade-4 recall is 0.5000. Thirty-two of 74 grade-3/4
examples were undercalled. Referable recall remains 0.9128, but 19 referable
cases were missed before the review workflow. The application therefore labels
low confidence and quality concerns as human-review states rather than a final
diagnosis.

Explanation artifacts are model-behaviour aids, not lesion confirmation or
causal evidence. Primary selected-model examples are image-only; supplementary
clinical SHAP/LIME is validation-only evidence from a separate multimodal
candidate using simulated inputs. No error finding was fed back into training,
calibration, threshold selection, or checkpoint selection.
