"""Neural network models for Clipping Bias Playground."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LogisticRegression(nn.Module):
    """Multinomial logistic regression for fast live synthetic experiments."""

    def __init__(self, in_features: int = 20, num_classes: int = 5):
        super().__init__()
        self.linear = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x.view(x.size(0), -1))


class SmallCNN(nn.Module):
    """Compact CNN for MNIST (~6.2k params, high DP-SNR, no BatchNorm)."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(16 * 3 * 3, 32)
        self.fc2 = nn.Linear(32, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))  # 28x28 -> 14x14
        x = self.pool(self.pool(F.relu(self.conv2(x))))  # 14x14 -> 7x7 -> 3x3
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class SmallMLP(nn.Module):
    """Fast 2-layer MLP for MNIST (~9.9k params, CPU-friendly, high DP-SNR)."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.pool = nn.AvgPool2d(2, 2)  # 28x28 -> 14x14 (196 features)
        self.fc1 = nn.Linear(14 * 14, 48)
        self.fc2 = nn.Linear(48, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(x).view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters in `model`."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(
    model_name: str,
    num_classes: int = 10,
    in_features: int = 20,
) -> nn.Module:
    """Factory function returning an initialized model."""
    key = model_name.lower().strip()
    if key in ("logreg", "logistic_regression"):
        return LogisticRegression(in_features=in_features, num_classes=num_classes)
    if key in ("small_cnn", "cnn"):
        return SmallCNN(num_classes=num_classes)
    if key in ("small_mlp", "mlp"):
        return SmallMLP(num_classes=num_classes)
    raise ValueError(
        f"Unknown model '{model_name}'. Expected 'logreg', 'small_cnn', or 'small_mlp'."
    )
