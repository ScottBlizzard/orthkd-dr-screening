# OrthKD: Extracting Generalized Clinical Knowledge from Heterogeneous Teachers for Lightweight Deployment

Project page and minimal reference implementation for the IJCAI 2026 AI and Health paper:

- **Yi Xu**, **Cheng Chen**, **Mufan Cao**
- **Tongji University**
- **IJCAI 2026, AI and Health Track**

## Abstract

OrthKD is a selective-trust knowledge distillation framework for diabetic retinopathy (DR) screening on resource-constrained devices. The method addresses expertise asymmetry in heterogeneous teacher ensembles: a strong CNN teacher provides reliable decision-level supervision, while a weaker Vision Transformer (ViT) teacher contributes complementary global structural information only at the feature level. Orthogonality constraints are imposed on teacher-specific student projections so that the transferred signals remain complementary rather than redundant. In the paper, OrthKD improves a lightweight MobileNetV3 student from 0.507 to 0.728 QWK on zero-shot Messidor-2 while preserving strong in-domain grading, referral AUC, and calibration.

## Method at a Glance

OrthKD is built around three design choices:

1. **Asymmetric teacher trust.**  
   The CNN teacher supervises both logits and features, while the weaker ViT teacher is trusted only as a source of feature-level context.

2. **Teacher-specific student projections.**  
   The student representation is decomposed into a CNN-guided branch and a ViT-guided branch through separate projection heads.

3. **Orthogonality regularization.**  
   The two projected student branches are encouraged to capture complementary evidence rather than collapsing to the same shortcut features.

## What Is Released Here

This repository provides a minimal, cleaned-up reference implementation of the core model-side components described in the paper:

- a MobileNetV3-based student model
- teacher-specific projection heads
- the OrthKD loss combining
  - supervised cross-entropy
  - CNN logit distillation
  - CNN feature distillation
  - ViT feature distillation
  - orthogonality regularization
- a short executable forward-pass example

## Current Scope

This repository is intentionally limited to the core method components.

The following items are **not public at this time**:

- the full training pipeline
- dataset preprocessing scripts
- experiment and ablation management code
- pretrained checkpoints

The goal of this repository is to document the central OrthKD design cleanly, rather than to mirror the full internal research codebase.

## Input and Output

### Input

- a preprocessed fundus image tensor of shape `[B, 3, H, W]`
- teacher logits from the strong CNN during training
- teacher feature tensors from both the CNN and the ViT during training

### Output

- student logits for 5-grade DR classification
- a compact student backbone feature vector
- teacher-specific projected student features used by the distillation loss

## Repository Structure

```text
orthkd-dr-screening/
├── orthkd/
│   ├── __init__.py
│   ├── student.py
│   ├── projectors.py
│   └── losses.py
├── example_forward.py
├── requirements.txt
└── README.md
```

## Minimal Usage

Install the minimal dependencies:

```bash
pip install -r requirements.txt
```

Run the standalone smoke test:

```bash
python example_forward.py
```

The example instantiates the student model, projection heads, and OrthKD loss, then executes one forward pass using random tensors to demonstrate the expected interfaces.

## Minimal API Example

```python
import torch

from orthkd import OrthKDLoss, OrthKDStudent, TeacherFeatureAdapters, TeacherSpecificProjectors

student = OrthKDStudent(num_classes=5, pretrained_backbone=False)
projectors = TeacherSpecificProjectors(student_dim=student.feature_dim, projection_dim=256)
adapters = TeacherFeatureAdapters(cnn_teacher_dim=1536, vit_teacher_dim=1024, projection_dim=256)
criterion = OrthKDLoss()

images = torch.randn(2, 3, 224, 224)
labels = torch.randint(0, 5, size=(2,))

student_output = student(images)
student_branches = projectors(student_output.features)
teacher_branches = adapters(torch.randn(2, 1536), torch.randn(2, 1024))

loss, metrics = criterion(
    student_logits=student_output.logits,
    labels=labels,
    cnn_teacher_logits=torch.randn(2, 5),
    student_branches=student_branches,
    teacher_branches=teacher_branches,
)
```

## Citation

If you find this repository useful, please cite the paper:

```bibtex
@inproceedings{xu2026orthkd,
  title={OrthKD: Extracting Generalized Clinical Knowledge from Heterogeneous Teachers for Lightweight Deployment},
  author={Xu, Yi and Chen, Cheng and Cao, Mufan},
  booktitle={Proceedings of the 35th International Joint Conference on Artificial Intelligence},
  year={2026}
}
```

## Contact

For questions about the paper, please contact:

- **Yi Xu**: 2351441@tongji.edu.cn
