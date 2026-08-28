"""CNN encoder following the method class used by Wehenkel et al. (2023)."""
from __future__ import annotations

import torch
from torch import nn


class WaveformEncoder(nn.Module):
    """Compact 1D CNN for conditional posterior estimation.

    The paper uses five strided convolutions and a 90-dimensional embedding.
    This smoke model preserves that inductive bias but uses fewer channels so it
    can train quickly on CPU and the 181-case local training subset.
    """

    def __init__(self, embedding_dim: int = 64, input_channels: int = 1) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(input_channels, 24, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv1d(24, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(3),
            nn.Conv1d(32, 40, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv1d(40, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(4),
        )
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 4, embedding_dim),
            nn.ReLU(),
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        return self.projection(self.features(waveform))
