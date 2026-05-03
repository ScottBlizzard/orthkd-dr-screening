"""
OrthKD public reference implementation.

Paper:
    OrthKD: Extracting Generalized Clinical Knowledge from Heterogeneous
    Teachers for Lightweight Deployment
    Yi Xu, Cheng Chen, Mufan Cao
    IJCAI 2026, AI and Health Track

This file contains the core OrthKD objective:
    1. cross-entropy on ground-truth labels
    2. logit distillation from the strong CNN teacher only
    3. feature distillation from both teachers
    4. orthogonality regularization between student projection heads
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .projectors import TwoBranchFeatures


@dataclass
class DistillationWeights:
    """Scalar weights used by the OrthKD objective."""

    alpha_ce: float = 0.2
    alpha_logit_kd: float = 0.4
    alpha_cnn_feat: float = 0.2
    alpha_vit_feat: float = 0.1
    alpha_orth: float = 0.1


@dataclass
class OrthKDLossBreakdown:
    """Numerical breakdown of the OrthKD objective."""

    total: float
    ce: float
    logit_kd: float
    cnn_feat: float
    vit_feat: float
    orth: float


class OrthKDLoss(nn.Module):
    """Compute the clean OrthKD training objective."""

    def __init__(
        self,
        temperature: float = 3.0,
        weights: DistillationWeights | None = None,
    ) -> None:
        super().__init__()
        self.temperature = temperature
        self.weights = weights or DistillationWeights()
        self.cross_entropy = nn.CrossEntropyLoss()

    def forward(
        self,
        student_logits: torch.Tensor,
        labels: torch.Tensor,
        cnn_teacher_logits: torch.Tensor,
        student_branches: TwoBranchFeatures,
        teacher_branches: TwoBranchFeatures,
    ) -> tuple[torch.Tensor, OrthKDLossBreakdown]:
        ce_loss = self.cross_entropy(student_logits, labels)

        student_log_probs = F.log_softmax(student_logits / self.temperature, dim=1)
        cnn_teacher_probs = F.softmax(cnn_teacher_logits.detach() / self.temperature, dim=1)
        logit_kd_loss = (
            F.kl_div(student_log_probs, cnn_teacher_probs, reduction="batchmean")
            * (self.temperature ** 2)
        )

        cnn_feat_loss = F.mse_loss(student_branches.cnn, teacher_branches.cnn.detach())
        vit_feat_loss = F.mse_loss(student_branches.vit, teacher_branches.vit.detach())
        orth_loss = torch.abs(
            F.cosine_similarity(student_branches.cnn, student_branches.vit, dim=1)
        ).mean()

        total_loss = (
            self.weights.alpha_ce * ce_loss
            + self.weights.alpha_logit_kd * logit_kd_loss
            + self.weights.alpha_cnn_feat * cnn_feat_loss
            + self.weights.alpha_vit_feat * vit_feat_loss
            + self.weights.alpha_orth * orth_loss
        )

        breakdown = OrthKDLossBreakdown(
            total=float(total_loss.item()),
            ce=float(ce_loss.item()),
            logit_kd=float(logit_kd_loss.item()),
            cnn_feat=float(cnn_feat_loss.item()),
            vit_feat=float(vit_feat_loss.item()),
            orth=float(orth_loss.item()),
        )
        return total_loss, breakdown
