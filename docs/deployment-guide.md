# Deployment guide

The local Python environment uses Python 3.12, Torch 2.15 and Torchvision 0.29. The app was built for Node 22. CORS defaults to loopback frontend origins. The frontend uses `NEXT_PUBLIC_RETINA_API` at build time. The backend uses `RETINA_ARTIFACTS`, `RETINA_DATA`, `RETINA_MANIFEST`, `RETINA_MODEL` and `RETINA_CORS` where overrides are needed. The startup scripts and Compose mapping bind host access to loopback. Docker definitions are supplied for a Docker-enabled machine with sufficient storage. Preserve local read-only mounts for dataset assets.

## Kaggle execution

Use the [Phase 2.1 v2 Kaggle guide](kaggle-v2.md) for the current notebook, frozen split, dependency profile and checkpoint recovery workflow. The original setup below describes the Phase 1 workflow.

1. Create a private notebook under your Kaggle account, accept the competition terms, and use Add Input to attach the official APTOS 2019 competition dataset. Ensure its root has `train.csv` and `train_images/`.
2. Create a private ZIP of source containing `retinaiq/`, `configs/`, `scripts/`, `requirements.txt` and `requirements-mlops.txt` at the archive root. Exclude data, manifests, model weights, test records and audit logs. Attach it as a private source input. Import `notebooks/retinaiq-kaggle.ipynb`.
3. Select a GPU accelerator, update the archive and APTOS paths, and run the setup and audit cells. Kaggle's preinstalled CUDA Torch/Torchvision pair must import successfully. Allow access to dependencies and Torchvision ImageNet weights or supply legally obtained weights from an approved location. Keep source and results private.
4. Run the candidate cell once per configuration, or run `sh scripts/train-candidates.sh` in a session with enough runtime. For short sessions, save the private output run directory and resume with the original options plus `--resume`. Reattach prior run outputs and copy candidate directories into `artifacts/runs` before selection. Retain matching configs, split fingerprints and benchmark conditions. The optional ordinal experiment uses an explicit weight and a new run name.
5. Run the selection cell after all nine CNN candidates finish. Record the chosen threshold and validation referral recall before enabling final evaluation. The final cell generates held-out metrics, confidence intervals, plots and optional explanations. Keep held-out outputs and derived retinal visuals private under competition and institutional requirements.
6. Bring back permitted reports and checkpoints to the local artifact paths. Review the evidence and apply the academic registry procedure prior to serving a checkpoint. Never point the public Internet at the academic service.

Kaggle credentials and GPU access were not available to the local execution. The notebook has no execution outputs.
