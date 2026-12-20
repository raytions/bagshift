"""Core MIL pooling layers shared across BagShift model architectures."""
from __future__ import annotations

import torch
from torch import nn
from torch.autograd import Function


class GradientReverse(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, gradient: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.scale * gradient, None


class GatedAttention(nn.Module):
    def __init__(self, hidden_dim: int, attention_dim: int, dropout: float):
        super().__init__()
        self.v = nn.Sequential(nn.Linear(hidden_dim, attention_dim), nn.Tanh())
        self.u = nn.Sequential(nn.Linear(hidden_dim, attention_dim), nn.Sigmoid())
        self.score = nn.Linear(attention_dim, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, instances: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if (~mask).all(dim=1).any():
            raise ValueError("Every bag must contain at least one valid instance")
        logits = self.score(self.v(instances) * self.u(instances)).squeeze(-1)
        logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
        weights = torch.softmax(logits, dim=1)
        pooled = torch.bmm(self.dropout(weights).unsqueeze(1), instances).squeeze(1)
        return pooled, weights
