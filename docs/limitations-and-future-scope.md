# Limitations and future scope

1. **Patient linkage and duplicates.** APTOS IDs identify images. Perceptual similarity flags can over-group unrelated fundus images and miss repeats. Review the candidate pairs, investigate robust embeddings and validate with authorized patient-grouped data.
2. **Simulated covariates.** Label-independent age and HbA1c support engineering evaluation. A clinical benefit claim requires prospective data with authorized real measurements and verified outcomes.
3. **Quality and attribution.** Heuristics detect some poor exposures and blur, with limited fundus-specific specificity. Use validated gradability labels, multisite camera analysis, shortcut probes and explanation stability analysis.
4. **Efficiency and resources.** The M2 host has 8 GiB RAM and limited SSD headroom. Keep data streaming, use remote GPU sessions only under authorized conditions and benchmark the final checkpoint on representative clinic CPU hardware.
5. **Deployment governance.** Loopback exposure and local storage support demonstration. Clinic use requires security and identity integration, protected audit, retention enforcement, external clinical evaluation, monitoring and device review.
