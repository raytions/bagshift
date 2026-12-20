"""PyTorch-2.10-compatible Nystrom attention.

Adapted from nystrom-attention 0.0.9 by Phil Wang under the MIT License.
Compatibility fixes replace in-place scaling of a multi-view tensor and pad on
the right so original tokens, especially the class token, retain their indices.
"""

from __future__ import annotations

from math import ceil

import torch
from torch import einsum, nn
import torch.nn.functional as F
from einops import rearrange, reduce


def iterative_pseudoinverse(matrix: torch.Tensor, iterations: int = 6) -> torch.Tensor:
    absolute = matrix.abs()
    columns = absolute.sum(dim=-1)
    rows = absolute.sum(dim=-2)
    estimate = rearrange(matrix, "... i j -> ... j i") / (columns.max() * rows.max())
    identity = rearrange(torch.eye(matrix.shape[-1], device=matrix.device), "i j -> () i j")
    for _ in range(iterations):
        product = matrix @ estimate
        estimate = 0.25 * estimate @ (
            13 * identity - product @ (15 * identity - product @ (7 * identity - product))
        )
    return estimate


class NystromAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        dim_head: int = 64,
        heads: int = 8,
        num_landmarks: int = 256,
        pinv_iterations: int = 6,
        residual: bool = True,
        residual_conv_kernel: int = 33,
        dropout: float = 0.0,
    ):
        super().__init__()
        inner_dim = heads * dim_head
        self.num_landmarks = num_landmarks
        self.pinv_iterations = pinv_iterations
        self.heads = heads
        self.scale = dim_head**-0.5
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
        self.residual = residual
        if residual:
            padding = residual_conv_kernel // 2
            self.residual_convolution = nn.Conv2d(
                heads, heads, (residual_conv_kernel, 1), padding=(padding, 0),
                groups=heads, bias=False,
            )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch, original_count, _ = tokens.shape
        heads, landmarks = self.heads, self.num_landmarks
        remainder = original_count % landmarks
        if remainder:
            tokens = F.pad(tokens, (0, 0, 0, landmarks - remainder), value=0)

        query, key, value = self.to_qkv(tokens).chunk(3, dim=-1)
        query, key, value = [
            rearrange(item, "b n (h d) -> b h n d", h=heads)
            for item in (query, key, value)
        ]
        query = query * self.scale
        group_size = ceil(original_count / landmarks)
        query_landmarks = reduce(query, "... (n l) d -> ... n d", "sum", l=group_size)
        key_landmarks = reduce(key, "... (n l) d -> ... n d", "sum", l=group_size)
        query_landmarks = query_landmarks / group_size
        key_landmarks = key_landmarks / group_size

        equation = "... i d, ... j d -> ... i j"
        similarity_1 = einsum(equation, query, key_landmarks)
        similarity_2 = einsum(equation, query_landmarks, key_landmarks)
        similarity_3 = einsum(equation, query_landmarks, key)
        attention_1, attention_2, attention_3 = [
            item.softmax(dim=-1) for item in (similarity_1, similarity_2, similarity_3)
        ]
        inverse = iterative_pseudoinverse(attention_2, self.pinv_iterations)
        output = (attention_1 @ inverse) @ (attention_3 @ value)
        if self.residual:
            output = output + self.residual_convolution(value)
        output = rearrange(output, "b h n d -> b n (h d)", h=heads)
        return self.to_out(output)[:, :original_count]
