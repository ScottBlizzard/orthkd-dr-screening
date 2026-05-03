"""
OrthKD public reference implementation.

Paper:
    OrthKD: Extracting Generalized Clinical Knowledge from Heterogeneous
    Teachers for Lightweight Deployment
    Yi Xu, Cheng Chen, Mufan Cao
    IJCAI 2026, AI and Health Track

This file contains the teacher-specific projection heads used to split the
student representation into a CNN-guided branch and a ViT-guided branch.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class TwoBranchFeatures:
    """Feature pair for the CNN-guided and ViT-guided branches."""

    cnn: torch.Tensor
    vit: torch.Tensor


class TeacherSpecificProjectors(nn.Module):
    """
    Project one student feature vector into two teacher-specific subspaces.

    The two projection heads are independent on purpose: OrthKD regularizes
    them to remain complementary rather than collapsing to the same evidence.
    """

    def __init__(self, student_dim: int, projection_dim: int = 256) -> None:
        super().__init__()
        self.cnn = nn.Linear(student_dim, projection_dim)
        self.vit = nn.Linear(student_dim, projection_dim)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for layer in (self.cnn, self.vit):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, student_features: torch.Tensor) -> TwoBranchFeatures:
        return TwoBranchFeatures(
            cnn=self.cnn(student_features),
            vit=self.vit(student_features),
        )


class TeacherFeatureAdapters(nn.Module):
    """
    Map teacher feature tensors into the same projection dimension as the student
    branches so feature-level distillation can be computed cleanly.
    """

    def __init__(
        self,
        cnn_teacher_dim: int,
        vit_teacher_dim: int,
        projection_dim: int = 256,
    ) -> None:
        super().__init__()
        self.cnn = (
            nn.Linear(cnn_teacher_dim, projection_dim)
            if cnn_teacher_dim != projection_dim
            else nn.Identity()
        )
        self.vit = (
            nn.Linear(vit_teacher_dim, projection_dim)
            if vit_teacher_dim != projection_dim
            else nn.Identity()
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for layer in (self.cnn, self.vit):
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(
        self,
        cnn_teacher_features: torch.Tensor,
        vit_teacher_features: torch.Tensor,
    ) -> TwoBranchFeatures:
        return TwoBranchFeatures(
            cnn=self.cnn(cnn_teacher_features),
            vit=self.vit(vit_teacher_features),
        )
