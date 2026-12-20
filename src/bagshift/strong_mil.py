from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from bagshift.model import GatedAttention


class CLAMSB(nn.Module):
    """Batched CLAM-SB adaptation with shared attention and instance clustering."""

    def __init__(
        self,
        visual_dim: int = 1536,
        hidden_dim: int = 512,
        embedding_dim: int = 128,
        attention_dim: int = 256,
        num_classes: int = 2,
        dropout: float = 0.25,
        k_sample: int = 8,
    ):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(visual_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)
        )
        self.pool = GatedAttention(hidden_dim, attention_dim, dropout)
        self.embedding = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, embedding_dim))
        self.classifier = nn.Linear(embedding_dim, num_classes)
        self.instance_classifiers = nn.ModuleList(
            nn.Linear(hidden_dim, 2) for _ in range(num_classes)
        )
        self.k_sample = int(k_sample)

    def _instance_loss(
        self,
        hidden: torch.Tensor,
        attention: torch.Tensor,
        mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        losses = []
        for index in range(len(hidden)):
            valid_hidden = hidden[index, mask[index]]
            valid_attention = attention[index, mask[index]]
            k = min(self.k_sample, max(1, len(valid_hidden) // 2))
            positive = valid_hidden[torch.topk(valid_attention, k).indices]
            negative = valid_hidden[torch.topk(-valid_attention, k).indices]
            instances = torch.cat([positive, negative])
            targets = torch.cat([
                torch.ones(k, dtype=torch.long, device=hidden.device),
                torch.zeros(k, dtype=torch.long, device=hidden.device),
            ])
            logits = self.instance_classifiers[int(labels[index])](instances)
            losses.append(F.cross_entropy(logits, targets))
        return torch.stack(losses)

    def forward_bag(
        self, bag: torch.Tensor, mask: torch.Tensor, labels: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        hidden = self.projector(bag)
        pooled, attention = self.pool(hidden, mask)
        embedding = F.normalize(self.embedding(pooled), dim=-1)
        output = {
            "embedding": embedding,
            "logits": self.classifier(embedding),
            "attention": attention,
        }
        if labels is not None:
            instance_loss_per_sample = self._instance_loss(hidden, attention, mask, labels)
            output["instance_loss_per_sample"] = instance_loss_per_sample
            output["instance_loss"] = instance_loss_per_sample.mean()
        return output

    def encode(self, bag: torch.Tensor, mask: torch.Tensor):
        output = self.forward_bag(bag, mask)
        return output["embedding"], output["logits"], output["attention"]


class DSMIL(nn.Module):
    """Masked batched dual-stream MIL following the official DSMIL aggregator."""

    def __init__(
        self,
        visual_dim: int = 1536,
        hidden_dim: int = 512,
        embedding_dim: int = 128,
        query_dim: int = 128,
        num_classes: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.projector = nn.Sequential(nn.LayerNorm(visual_dim), nn.Linear(visual_dim, hidden_dim), nn.ReLU())
        self.instance_classifier = nn.Linear(hidden_dim, num_classes)
        self.query = nn.Sequential(
            nn.Linear(hidden_dim, query_dim), nn.ReLU(), nn.Linear(query_dim, query_dim), nn.Tanh()
        )
        self.value = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        self.bag_classifier = nn.Conv1d(num_classes, num_classes, kernel_size=hidden_dim)
        self.embedding = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, embedding_dim))

    def forward_bag(
        self, bag: torch.Tensor, mask: torch.Tensor, labels: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        hidden = self.projector(bag)
        instance_logits = self.instance_classifier(hidden)
        masked_instance_logits = instance_logits.masked_fill(~mask.unsqueeze(-1), -torch.inf)
        critical_indices = masked_instance_logits.argmax(dim=1)
        critical = hidden.gather(
            1, critical_indices.unsqueeze(-1).expand(-1, -1, hidden.shape[-1])
        )
        queries = self.query(hidden)
        critical_queries = self.query(critical)
        scores = torch.einsum("bnq,bcq->bnc", queries, critical_queries) / math.sqrt(queries.shape[-1])
        scores = scores.masked_fill(~mask.unsqueeze(-1), torch.finfo(scores.dtype).min)
        class_attention = scores.softmax(dim=1)
        values = self.value(hidden)
        bag_features = torch.einsum("bnc,bnh->bch", class_attention, values)
        logits = self.bag_classifier(bag_features).squeeze(-1)
        pooled = bag_features.mean(dim=1)
        attention = class_attention.mean(dim=-1)
        return {
            "embedding": F.normalize(self.embedding(pooled), dim=-1),
            "logits": logits,
            "attention": attention,
            "max_instance_logits": masked_instance_logits.max(dim=1).values,
        }

    def encode(self, bag: torch.Tensor, mask: torch.Tensor):
        output = self.forward_bag(bag, mask)
        return output["embedding"], output["logits"], output["attention"]


class TransLayer(nn.Module):
    def __init__(self, dim: int, heads: int, num_landmarks: int, dropout: float):
        super().__init__()
        from bagshift.nystrom import NystromAttention
        self.norm = nn.LayerNorm(dim)
        self.attention = NystromAttention(
            dim=dim,
            dim_head=dim // heads,
            heads=heads,
            num_landmarks=num_landmarks,
            pinv_iterations=6,
            residual=True,
            dropout=dropout,
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens + self.attention(self.norm(tokens))


class PPEG(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.convolutions = nn.ModuleList(
            nn.Conv2d(dim, dim, kernel, 1, kernel // 2, groups=dim) for kernel in (7, 5, 3)
        )

    def forward(self, tokens: torch.Tensor, side: int) -> torch.Tensor:
        class_token, patches = tokens[:, :1], tokens[:, 1:]
        grid = patches.transpose(1, 2).reshape(len(tokens), patches.shape[-1], side, side)
        encoded = grid
        for convolution in self.convolutions:
            encoded = encoded + convolution(grid)
        return torch.cat([class_token, encoded.flatten(2).transpose(1, 2)], dim=1)


class TransMIL(nn.Module):
    """TransMIL bag classifier with Nystrom attention and PPEG."""

    def __init__(
        self,
        visual_dim: int = 1536,
        hidden_dim: int = 512,
        embedding_dim: int = 128,
        num_classes: int = 2,
        heads: int = 8,
        num_landmarks: int = 256,
        dropout: float = 0.1,
        use_ppeg: bool = True,
    ):
        super().__init__()
        self.projector = nn.Sequential(nn.Linear(visual_dim, hidden_dim), nn.ReLU())
        self.class_token = nn.Parameter(torch.randn(1, 1, hidden_dim))
        self.layer1 = TransLayer(hidden_dim, heads, num_landmarks, dropout)
        self.position = PPEG(hidden_dim) if use_ppeg else None
        self.use_ppeg = use_ppeg
        self.layer2 = TransLayer(hidden_dim, heads, num_landmarks, dropout)
        self.norm = nn.LayerNorm(hidden_dim)
        self.embedding = nn.Linear(hidden_dim, embedding_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    @staticmethod
    def _square_tokens(bag: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, int]:
        max_count = int(mask.sum(dim=1).max())
        side = math.ceil(math.sqrt(max_count))
        target = side * side
        samples = []
        for index in range(len(bag)):
            valid = bag[index, mask[index]]
            repeated = torch.arange(target, device=bag.device) % len(valid)
            samples.append(valid[repeated])
        return torch.stack(samples), side

    def forward_bag(
        self, bag: torch.Tensor, mask: torch.Tensor, labels: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        patches, side = self._square_tokens(bag, mask)
        patches = self.projector(patches)
        class_token = self.class_token.expand(len(patches), -1, -1)
        tokens = self.layer1(torch.cat([class_token, patches], dim=1))
        if self.position is not None:
            tokens = self.position(tokens, side)
        tokens = self.layer2(tokens)
        representation = self.norm(tokens)[:, 0]
        attention = mask.float() / mask.sum(dim=1, keepdim=True).clamp_min(1)
        return {
            "embedding": F.normalize(self.embedding(representation), dim=-1),
            "logits": self.classifier(representation),
            # TransMIL does not expose token attention in the official interface.
            "attention": attention,
        }

    def encode(self, bag: torch.Tensor, mask: torch.Tensor):
        output = self.forward_bag(bag, mask)
        return output["embedding"], output["logits"], output["attention"]


def build_strong_mil(name: str, config: dict[str, Any]) -> nn.Module:
    architectures = {"clam_sb": CLAMSB, "dsmil": DSMIL, "transmil": TransMIL}
    if name not in architectures:
        raise ValueError(f"Unknown strong MIL architecture: {name}")
    return architectures[name](**config)


class StrongMILLoss(nn.Module):
    def __init__(self, architecture: str, config: dict[str, float], class_weights: torch.Tensor):
        super().__init__()
        self.architecture = architecture
        self.config = config
        self.register_buffer("class_weights", class_weights)

    def forward(self, output: dict[str, torch.Tensor], labels: torch.Tensor) -> dict[str, torch.Tensor]:
        raw_bag_per_sample = F.cross_entropy(
            output["logits"], labels, self.class_weights, reduction="none"
        )
        # Match PyTorch's weighted-mean cross entropy exactly while retaining
        # per-case losses for the policy-wise maximum.
        normalizer = self.class_weights[labels].sum().clamp_min(torch.finfo(raw_bag_per_sample.dtype).eps)
        bag_per_sample = raw_bag_per_sample * len(labels) / normalizer
        auxiliary_per_sample = torch.zeros_like(bag_per_sample)
        if self.architecture == "clam_sb":
            auxiliary_per_sample = output["instance_loss_per_sample"]
        elif self.architecture == "dsmil":
            raw_auxiliary_per_sample = F.cross_entropy(
                output["max_instance_logits"], labels, self.class_weights, reduction="none"
            )
            auxiliary_per_sample = raw_auxiliary_per_sample * len(labels) / normalizer
        bag_weight = float(self.config.get("bag_weight", 1.0))
        total_per_sample = (
            bag_weight * bag_per_sample + (1.0 - bag_weight) * auxiliary_per_sample
        )
        return {
            "total": total_per_sample.mean(),
            "bag": bag_per_sample.mean(),
            "auxiliary": auxiliary_per_sample.mean(),
            "per_sample_total": total_per_sample,
        }
