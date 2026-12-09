"""ConvNeXt multi-task regressor and competition-target decoding."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

from .data import TargetStats


class ConvNeXtRainModel(nn.Module):
    """Predict rain amount, rain presence, log rate, and log coverage."""

    def __init__(self, *, pretrained: bool = True):
        super().__init__()
        weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        self.base = convnext_tiny(weights=weights)
        features = self.base.classifier[2].in_features
        self.base.classifier[2] = nn.Linear(features, 4)
        nn.init.normal_(self.base.classifier[2].weight, std=0.01)
        nn.init.zeros_(self.base.classifier[2].bias)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.base(image)


def decode_outputs(outputs: np.ndarray, stats: TargetStats) -> tuple[np.ndarray, np.ndarray]:
    """Return direct rain-amount and rate×coverage predictions in original units."""
    direct = np.maximum(outputs[:, 0] * 10.0, 0.0)
    rate_log = outputs[:, 2] * stats.rate_std + stats.rate_mean
    coverage_log = outputs[:, 3] * stats.coverage_std + stats.coverage_mean
    rate = np.expm1(np.clip(rate_log, -10.0, 5.0))
    coverage = np.expm1(np.clip(coverage_log, -10.0, 5.0))
    product = np.maximum(rate * coverage, 0.0)
    return direct.astype(np.float32), product.astype(np.float32)


def competition_prediction(outputs: np.ndarray, stats: TargetStats) -> np.ndarray:
    direct, product = decode_outputs(outputs, stats)
    return 0.7 * direct + 0.3 * product
