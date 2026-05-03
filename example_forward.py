"""
Minimal OrthKD forward-pass example.

Paper:
    OrthKD: Extracting Generalized Clinical Knowledge from Heterogeneous
    Teachers for Lightweight Deployment
    Yi Xu, Cheng Chen, Mufan Cao
    IJCAI 2026, AI and Health Track
"""

from __future__ import annotations

import torch

from orthkd import OrthKDLoss, OrthKDStudent, TeacherFeatureAdapters, TeacherSpecificProjectors


def main() -> None:
    batch_size = 2
    num_classes = 5
    image_size = 224
    cnn_teacher_dim = 1536
    vit_teacher_dim = 1024
    projection_dim = 256

    images = torch.randn(batch_size, 3, image_size, image_size)
    labels = torch.randint(0, num_classes, size=(batch_size,))

    student = OrthKDStudent(num_classes=num_classes, pretrained_backbone=False)
    projectors = TeacherSpecificProjectors(
        student_dim=student.feature_dim,
        projection_dim=projection_dim,
    )
    adapters = TeacherFeatureAdapters(
        cnn_teacher_dim=cnn_teacher_dim,
        vit_teacher_dim=vit_teacher_dim,
        projection_dim=projection_dim,
    )
    criterion = OrthKDLoss()

    student_output = student(images)
    student_branches = projectors(student_output.features)

    cnn_teacher_logits = torch.randn(batch_size, num_classes)
    cnn_teacher_features = torch.randn(batch_size, cnn_teacher_dim)
    vit_teacher_features = torch.randn(batch_size, vit_teacher_dim)
    teacher_branches = adapters(cnn_teacher_features, vit_teacher_features)

    loss, metrics = criterion(
        student_logits=student_output.logits,
        labels=labels,
        cnn_teacher_logits=cnn_teacher_logits,
        student_branches=student_branches,
        teacher_branches=teacher_branches,
    )

    print("Student logits shape:", tuple(student_output.logits.shape))
    print("Student feature shape:", tuple(student_output.features.shape))
    print("CNN branch shape:", tuple(student_branches.cnn.shape))
    print("ViT branch shape:", tuple(student_branches.vit.shape))
    print("Total loss:", round(loss.item(), 6))
    print("Loss breakdown:", metrics)


if __name__ == "__main__":
    main()
