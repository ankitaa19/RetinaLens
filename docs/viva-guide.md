# Ten-minute viva

| Time | Demonstration |
| --- | --- |
| 0:00–1:00 | Present Case Study 41 and the task of five-grade fundus screening research. |
| 1:00–2:15 | Show the real APTOS class counts, data fingerprint and imbalance. |
| 2:15–3:30 | Explain exact and perceptual duplicate grouping and patient-ID limitations. |
| 3:30–4:30 | Compare the original, resize, crop and augmentation examples. Explain why clinical inputs are simulated. |
| 4:30–5:45 | Compare nine validation candidates and explain the locked ResNet50 Baseline choice. |
| 5:45–7:00 | Demonstrate image quality, calibrated prediction, abstention and the checkpoint integrity gate. |
| 7:00–8:15 | Walk through held-out QWK, referable recall, calibration and error analysis. |
| 8:15–9:15 | Show Grad-CAM/LIME and explain why supplementary SHAP is not selected-model evidence. |
| 9:15–10:00 | Discuss human review, privacy boundary, limitations and deployment constraints. |

## Viva questions and concise answers

1. **Why QWK?** It penalizes distant grade disagreements more than adjacent mistakes.
2. **Why group duplicates?** Near copies across splits can inflate generalization estimates.
3. **What prevents clinical leakage?** Simulated values derive only from a seed and ID; scaling fits training data.
4. **Which data set temperature?** Validation only; the test set remains locked until final evaluation.
5. **What is abstention?** A fixed confidence or quality gate sends the case to human review.
6. **Why review image quality?** Low-quality images can make any score less reliable.
7. **What is referable DR here?** Grades 2–4, used for a screening-oriented sensitivity measure.
8. **Why not use accuracy alone?** It hides class imbalance and the severity of errors.
9. **Why ResNet50 Baseline?** It led eligible validation candidates under the frozen policy.
10. **Why not choose on the test set?** That would contaminate the final estimate.
11. **Why can enhancement lose?** CLAHE/cropping can alter useful signals or add variance.
12. **Why can multimodal lose?** Simulated variables may add noise and are not genuine clinical records.
13. **What does calibration do?** It aligns confidence with observed validation frequencies without changing class order.
14. **What is ECE?** A bin-based gap between predicted confidence and accuracy.
15. **What is Brier score?** A proper scoring rule for probability error.
16. **What is Grad-CAM?** A coarse gradient-based visual attribution for a CNN class.
17. **What is image LIME?** A local perturbation explanation over image regions.
18. **What is clinical SHAP?** A local/global attribution method for supplementary clinical inputs.
19. **Are heatmaps lesions?** No; they are model attributions, not clinical localization proof.
20. **What happens to an empty CAM?** The API returns an explicit unavailable state, not a neutral heatmap.
21. **Why are clinical SHAP results separate?** The selected model is image-only; SHAP belongs to another validation candidate.
22. **What must a clinician see?** Image quality, probabilities, uncertainty/review state, model version and explanation limits.
23. **What must stay local?** Fundus images, patient information, model weights and private audit evidence.
24. **Is it a diagnostic device?** No; it is an educational research prototype.
25. **What is the biggest performance concern?** Weak advanced-grade performance and severe underestimation.
26. **What does grade-4 recall show?** Only half of held-out grade-4 cases were classified as grade 4.
27. **Why report referable recall too?** Screening may refer an advanced case even when its exact grade is wrong.
28. **Can patient isolation be claimed?** No, because patient identifiers are unavailable.
29. **How are artifacts verified?** SHA-256 checks bind checkpoint, lock, reports and imported archive.
30. **What is release locking?** Recording the approved candidate and immutable evidence before held-out evaluation.
31. **What does DVC provide?** Reproducible pipeline definitions and dataset-artifact provenance, not a clinical registry.
32. **What does MLflow evidence provide?** Experiment-compatible metadata, not proof of a production promotion.
33. **What does monitoring measure?** Local request/quality/confidence summaries; not real-world drift validation.
34. **Why avoid logging images?** It minimizes privacy exposure and supports local-only processing.
35. **How are uploads constrained?** PNG/JPEG checks, byte limits, safe decoding and path-free handling.
36. **Why no webcam photo claim?** Ordinary photos are not validated retinal fundus inputs.
37. **What is CPU p95 latency?** A forward-pass timing percentile, not complete API latency.
38. **Does the model meet deployment latency?** Not established: legacy P95 exceeded the target and API timing differs.
39. **What is required before clinical use?** External validation, prospective workflow study, governance and regulatory review.
40. **What is the conclusion?** The project demonstrates reproducible research infrastructure, not clinical readiness.
