"""Training-time hard-instance masking baselines for attention MIL.

Both baselines only edit the validity mask of the training ``full`` view, so the
model, data pipeline, EMA-teacher checkpointing and evaluation are unchanged.

* ``mhim`` (MHIM-MIL, Tang et al., ICCV 2023): rank instances by the momentum
  teacher's attention on the full bag, randomly mask ``high_mask_fraction`` of
  the top ``high_fraction`` instances, and add a cosine consistency between the
  student's masked-bag embedding and the teacher's full-bag embedding.
* ``mi_dropout`` (MIL-Dropout, Zhu et al., ICML 2025; follows the authors'
  ``dropout.py``): on the student's projected instance features, score each
  instance by sigmoid(mean over features), take the ``topk`` highest, add each
  one's ``kernel`` most cosine-similar instances, zero those rows and rescale
  the bag by N / (N - dropped).  Applied every training step via a forward hook
  on ``model.projector``; never at evaluation (the EMA teacher has no hook).

Hyperparameters are fixed in the configs before any test evaluation.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _top_count(valid: int, fraction: float) -> int:
    return max(1, math.ceil(valid * fraction))


@torch.no_grad()
def mhim_mask(
    attention: torch.Tensor, mask: torch.Tensor, high_fraction: float, high_mask_fraction: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """attention/mask: [B, N]. Returns a new mask with hard (high-attention) instances removed."""
    new_mask = mask.clone()
    for row in range(len(mask)):
        valid = int(mask[row].sum())
        if valid < 2:
            continue
        top = attention[row].masked_fill(~mask[row], -1.0).topk(_top_count(valid, high_fraction)).indices
        drop = min(valid - 1, math.ceil(len(top) * high_mask_fraction))
        order = torch.randperm(len(top), generator=generator, device="cpu").to(top.device)
        new_mask[row, top[order[:drop]]] = False
    return new_mask


def mi_dropout_hidden(hidden: torch.Tensor, mask: torch.Tensor, topk: int, kernel: int) -> torch.Tensor:
    """hidden: [B, N, H] projected instances; padded rows (mask False) are ignored."""
    output = hidden.clone()
    for row in range(len(mask)):
        valid_index = mask[row].nonzero().squeeze(1)
        n = len(valid_index)
        if n <= 1 or topk <= 0:
            continue
        features = hidden[row, valid_index]
        importance = torch.sigmoid(features.mean(-1))
        top = importance.topk(min(topk, n)).indices
        normed = F.normalize(features.detach().float(), dim=-1)
        similarity = normed[top] @ normed.T  # self-similarity is the maximum, so top rows are included
        drop = similarity.topk(min(n, kernel + 1), dim=1).indices.reshape(-1).unique()
        if len(drop) >= n:
            continue
        keep = torch.ones(n, dtype=hidden.dtype, device=hidden.device)
        keep[drop] = 0
        output[row, valid_index] = features * keep[:, None] * (n / (n - len(drop)))
    return output


class InstanceMasking:
    def __init__(self, config: dict):
        self.name = str(config["name"])
        if self.name not in {"mhim", "mi_dropout"}:
            raise ValueError(f"Unknown instance masking baseline: {self.name}")
        self.config = config
        self.consistency_weight = float(config.get("consistency_weight", 0.0)) if self.name == "mhim" else 0.0
        self.generator = torch.Generator().manual_seed(int(config.get("seed", 0)))
        self._mask: torch.Tensor | None = None

    def attach(self, model) -> None:
        """MIL-Dropout acts inside the student; call after the EMA teacher is copied."""
        if self.name != "mi_dropout":
            return

        def hook(module, inputs, output):
            if not module.training or self._mask is None or self._mask.shape != output.shape[:2]:
                return output
            return mi_dropout_hidden(output, self._mask, int(self.config["topk"]), int(self.config["kernel"]))

        model.projector.register_forward_hook(hook)

    def mask(self, model, batch: dict, teacher_attention: torch.Tensor) -> torch.Tensor:
        mask = batch["mask_full"]
        if self.name == "mhim":
            return mhim_mask(
                teacher_attention.float(), mask, float(self.config["high_fraction"]),
                float(self.config["high_mask_fraction"]), self.generator,
            )
        self._mask = mask  # consumed by the projector hook; the bag itself is unchanged
        return mask

    def add_consistency(self, losses: dict, student_embedding: torch.Tensor, teacher_embedding: torch.Tensor) -> dict:
        if self.consistency_weight <= 0:
            return losses
        consistency = (1 - (student_embedding.float() * teacher_embedding.float()).sum(-1)).mean()
        return {**losses, "total": losses["total"] + self.consistency_weight * consistency,
                "mhim_consistency": consistency}


def load_initial_weights(model, teacher, config: dict, seed: int) -> None:
    """MHIM initialises from a trained baseline of the same seed (``init_checkpoint`` with ``{seed}``)."""
    template = config.get("init_checkpoint")
    if not template:
        return
    from bagshift.config import resolve_path

    checkpoint = torch.load(resolve_path(str(template).format(seed=seed)), map_location="cpu", weights_only=False)
    if int(checkpoint["config"]["seed"]) != seed:
        raise RuntimeError("init_checkpoint seed does not match the training seed")
    model.load_state_dict(checkpoint["model"])
    teacher.model.load_state_dict(checkpoint["model"])
