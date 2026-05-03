"""
OrthKD public reference implementation.

Paper:
    OrthKD: Extracting Generalized Clinical Knowledge from Heterogeneous
    Teachers for Lightweight Deployment
    Yi Xu, Cheng Chen, Mufan Cao
    IJCAI 2026, AI and Health Track

This file contains a clean MobileNetV3-based student model that exposes
both classification logits and a compact backbone feature vector for
distillation.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_large


@dataclass
class StudentOutput:
    """Container for student forward-pass outputs."""

    logits: torch.Tensor
    features: torch.Tensor


def _build_mobilenet_v3_large(pretrained: bool) -> nn.Module:
    """Build a MobileNetV3-Large backbone while handling torchvision API differences."""
    try:
        from torchvision.models import MobileNet_V3_Large_Weights

        weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        return mobilenet_v3_large(weights=weights)
    except Exception:
        return mobilenet_v3_large(pretrained=pretrained)


class OrthKDStudent(nn.Module):
    """
    MobileNetV3-based student used in OrthKD.

    The student exports:
    - logits for 5-grade DR classification
    - a backbone feature vector used by teacher-specific projection heads
    """

    def __init__(
        self,
        num_classes: int = 5,
        pretrained_backbone: bool = False,
        hidden_dim: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        self.backbone = _build_mobilenet_v3_large(pretrained_backbone)
        self.feature_dim = self.backbone.classifier[0].in_features
        self.backbone.classifier = nn.Identity()

        self.classifier = nn.Sequential(
            nn.LayerNorm(self.feature_dim),
            nn.Dropout(dropout),
            nn.Linear(self.feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, num_classes),
        )

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for module in self.classifier.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        """Return the flattened student backbone features."""
        features = self.backbone(images)
        if features.dim() > 2:
            features = torch.flatten(features, 1)
        return features

    def forward(self, images: torch.Tensor) -> StudentOutput:
        """Run the student model and return logits plus distillation features."""
        features = self.forward_features(images)
        logits = self.classifier(features)
        return StudentOutput(logits=logits, features=features)
