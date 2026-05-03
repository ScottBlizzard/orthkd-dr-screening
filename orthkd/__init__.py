"""
OrthKD public reference implementation.

Paper:
    OrthKD: Extracting Generalized Clinical Knowledge from Heterogeneous
    Teachers for Lightweight Deployment
    Yi Xu, Cheng Chen, Mufan Cao
    IJCAI 2026, AI and Health Track
"""

from .losses import DistillationWeights, OrthKDLoss, OrthKDLossBreakdown
from .projectors import TeacherFeatureAdapters, TeacherSpecificProjectors, TwoBranchFeatures
from .student import OrthKDStudent, StudentOutput

__all__ = [
    "DistillationWeights",
    "OrthKDLoss",
    "OrthKDLossBreakdown",
    "OrthKDStudent",
    "StudentOutput",
    "TeacherFeatureAdapters",
    "TeacherSpecificProjectors",
    "TwoBranchFeatures",
]
