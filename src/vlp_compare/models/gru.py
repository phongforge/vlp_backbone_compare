from __future__ import annotations

import torch
from torch import nn


class _GRUHead(nn.Module):
    def __init__(self, input_size: int = 2, hidden_size: int = 24) -> None:
        super().__init__()
        self.gru = nn.GRU(input_size=input_size, hidden_size=hidden_size, num_layers=2, batch_first=True)
        self.out = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, hidden = self.gru(x)
        return self.out(hidden[-1])


class GRURegressor(nn.Module):
    """Three-head GRU regressor.

    Input:  (B, 3, 2)
    Output: (B, 3)
    """

    backbone_name = "gru"

    def __init__(self, input_size: int = 2, hidden_size: int = 24) -> None:
        super().__init__()
        self.x_head = _GRUHead(input_size=input_size, hidden_size=hidden_size)
        self.y_head = _GRUHead(input_size=input_size, hidden_size=hidden_size)
        self.z_head = _GRUHead(input_size=input_size, hidden_size=hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1:] != (3, 2):
            raise ValueError(f"GRURegressor expects input shape (B, 3, 2), got {tuple(x.shape)}")
        return torch.cat([self.x_head(x), self.y_head(x), self.z_head(x)], dim=1)
