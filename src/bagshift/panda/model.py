from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from bagshift.model import GatedAttention, GradientReverse


class PandaMIL(nn.Module):
    def __init__(
        self,
        visual_dim: int = 1536,
        hidden_dim: int = 256,
        embedding_dim: int = 128,
        attention_dim: int = 128,
        num_classes: int = 6,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.projector = nn.Sequential(
            nn.LayerNorm(visual_dim), nn.Linear(visual_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout)
        )
        self.pool = GatedAttention(hidden_dim, attention_dim, dropout)
        self.embedding = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, embedding_dim))
        self.classifier = nn.Linear(embedding_dim, num_classes)
        self.provider_head = nn.Linear(embedding_dim, 2)
        self.count_head = nn.Linear(embedding_dim, 8)

    def encode(self, bag: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.projector(bag)
        pooled, attention = self.pool(hidden, mask)
        embedding = F.normalize(self.embedding(pooled), dim=-1)
        return embedding, self.classifier(embedding), attention

    def forward(self, batch: dict[str, torch.Tensor], grl_scale: float = 1.0) -> dict[str, torch.Tensor]:
        emb_a, logits_a, attention_a = self.encode(batch["view_a"], batch["mask_a"])
        emb_b, logits_b, attention_b = self.encode(batch["view_b"], batch["mask_b"])
        nuisance = GradientReverse.apply((emb_a + emb_b) / 2, grl_scale)
        return {
            "embedding_a": emb_a,
            "embedding_b": emb_b,
            "logits_a": logits_a,
            "logits_b": logits_b,
            "attention_a": attention_a,
            "attention_b": attention_b,
            "provider_logits": self.provider_head(nuisance),
            "count_logits": self.count_head(nuisance),
        }


class PandaLoss(nn.Module):
    def __init__(self, config: dict[str, float], class_weights: torch.Tensor):
        super().__init__()
        self.config = config
        self.register_buffer("class_weights", class_weights)

    def forward(self, output: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        per_a = F.cross_entropy(output["logits_a"], batch["label"], self.class_weights, reduction="none")
        per_b = F.cross_entropy(output["logits_b"], batch["label"], self.class_weights, reduction="none")
        classification = (per_a.mean() + per_b.mean()) / 2
        worst = torch.maximum(per_a, per_b).mean()
        consistency = (1 - (output["embedding_a"] * output["embedding_b"]).sum(-1)).mean()
        provider = F.cross_entropy(output["provider_logits"], batch["provider"])
        count = F.cross_entropy(output["count_logits"], batch["count_bucket"])
        total = (
            classification
            + float(self.config["consistency_weight"]) * consistency
            + float(self.config["worst_policy_weight"]) * worst
            + float(self.config["provider_adversary_weight"]) * provider
            + float(self.config["count_adversary_weight"]) * count
        )
        return {"total": total, "classification": classification, "worst": worst,
                "consistency": consistency, "provider": provider, "count": count}

