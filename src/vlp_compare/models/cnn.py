from __future__ import annotations

import torch
from torch import nn


class ResidualConv1dBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, channels),
        )
        self.activation = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.net(x))


class CNNRegressor(nn.Module):
    """CNN backbone using the same input tensor as the GRU.

    Input:  (B, 3, 2)
    Output: (B, 3)
    """

    backbone_name = "cnn"

    def __init__(self) -> None:
        super().__init__()
        channels = 32
        head_hidden = 43
        self.backbone = nn.Sequential(
            nn.Conv1d(2, channels, kernel_size=1),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            ResidualConv1dBlock(channels),
        )
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels * 3, head_hidden),
            nn.LayerNorm(head_hidden),
            nn.SiLU(),
            nn.Linear(head_hidden, 3, bias=False),
        )
        self.output_scale = nn.Parameter(torch.ones(()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1:] != (3, 2):
            raise ValueError(f"CNNRegressor expects input shape (B, 3, 2), got {tuple(x.shape)}")
        features = self.backbone(x.transpose(1, 2))
        return self.regressor(features) * self.output_scale
