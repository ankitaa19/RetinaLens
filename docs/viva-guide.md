# Ten-minute viva

| Time | Demonstration |
| --- | --- |
| 0:00–1:00 | Present Case Study 41 and the task of five-grade fundus screening research. |
| 1:00–2:15 | Show the real APTOS class counts, data fingerprint and imbalance. |
| 2:15–3:30 | Explain exact and perceptual duplicate grouping and patient-ID limitations. |
| 3:30–4:30 | Compare the original, resize, crop and augmentation examples. Explain why clinical inputs are simulated. |
| 4:30–5:45 | Compare majority, clinical baseline and smoke results. Explain why a full comparison is pending. |
| 5:45–7:00 | Demonstrate image quality and the unavailable prediction state. Explain the checkpoint gate. |
| 7:00–8:15 | Walk through QWK, referable recall, temperature and abstention using validation evidence. |
| 8:15–9:15 | Show Grad-CAM, SHAP and LIME fixture test paths, then show MLflow and audit screens. |
| 9:15–10:00 | Discuss the clinic boundary, human review and next verification steps. |

## Technical questions

- Why use QWK? It penalizes distant grade disagreements more than adjacent grade errors.
- Why split by duplicate groups? A near copy in both training and validation can inflate measured generalization.
- What prevents target leakage from simulated features? The generator uses only a seed and ID, and scaling fits training data.
- Which samples inform temperature? Validation samples only. The test set measures the locked pipeline.
- What does SHAP hold fixed? The retinal image while imputing or perturbing clinical covariates against a training-derived background.
- What is the difference between an uncertainty gate and an image-quality gate? One acts on prediction confidence and the other on measurable input characteristics.
- Why does the backend reject the smoke checkpoint? Its training subset and random initialization serve integration validation.
- How does rollback work? Restore a reviewed registry alias and matching checkpoint path and verify the served version.
