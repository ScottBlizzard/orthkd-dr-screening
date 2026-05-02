# OrthKD: Extracting Generalized Clinical Knowledge from Heterogeneous Teachers for Lightweight Deployment

Official project page for the IJCAI 2026 AI and Health paper.

## Overview

OrthKD is a selective-trust knowledge distillation framework for diabetic retinopathy (DR) screening on resource-constrained devices. The method addresses expertise asymmetry in heterogeneous teacher ensembles: a strong CNN teacher provides reliable decision-level supervision, while a weaker ViT teacher contributes complementary global structural features at the feature level only. Orthogonality constraints are used to keep the transferred signals complementary rather than redundant.

In the paper, OrthKD improves a lightweight MobileNetV3 student from 0.507 to 0.728 QWK on zero-shot Messidor-2 while maintaining strong in-domain grading, referral AUC, and calibration.

## Repository Status

This repository is being prepared for public release.

Code, training scripts, pretrained checkpoints, and detailed reproduction instructions are currently being organized and cleaned up. We plan to release the full implementation after the conference.

## Planned Release

The public release is expected to include:

- training and evaluation code
- preprocessing and dataset preparation notes
- model configuration files
- pretrained checkpoints
- inference examples

## Paper

**Title:** OrthKD: Extracting Generalized Clinical Knowledge from Heterogeneous Teachers for Lightweight Deployment

**Authors:** Yi Xu, Cheng Chen, Mufan Cao

**Venue:** IJCAI 2026, AI and Health Track

## Contact

For questions about the paper, please contact the corresponding author:

- Yi Xu: 2351441@tongji.edu.cn

## Citation

If you find this work useful, please cite the paper. A BibTeX entry will be added here after publication.
