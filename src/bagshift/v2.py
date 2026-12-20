from __future__ import annotations

import copy
import math
from collections.abc import Iterable

import torch
from torch import nn
import torch.nn.functional as F


class ModelEMA:
    """Exponential moving-average teacher updated only from the student."""

    def __init__(self, model: nn.Module, decay: float = 0.99):
        if not 0.0 <= decay < 1.0:
            raise ValueError("EMA decay must be in [0, 1)")
        self.model = copy.deepcopy(model).eval()
        self.decay = float(decay)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, student: nn.Module) -> None:
        teacher_parameters = dict(self.model.named_parameters())
        for name, parameter in student.named_parameters():
            teacher_parameters[name].lerp_(parameter.detach(), 1.0 - self.decay)
        teacher_buffers = dict(self.model.named_buffers())
        for name, buffer in student.named_buffers():
            teacher_buffers[name].copy_(buffer.detach())


def encode_policy_views(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    view_names: Iterable[str],
) -> dict[str, dict[str, torch.Tensor]]:
    output = {}
    for name in view_names:
        embedding, logits, attention = model.encode(batch[f"view_{name}"], batch[f"mask_{name}"])
        output[name] = {"embedding": embedding, "logits": logits, "attention": attention}
    return output


class BagShiftV2Loss(nn.Module):
    """Reference anchor plus configurable policy-risk controls.

    The generic controls (mean supervised policy risk, reference-to-policy KL,
    and worst-policy risk) share the same sampled views.  CVaR and EMA-teacher
    distillation remain optional diagnostics.
    """

    def __init__(self, config: dict, class_weights: torch.Tensor):
        super().__init__()
        self.config = config
        self.register_buffer("class_weights", class_weights)

    def _cross_entropy(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits, labels, self.class_weights, reduction="none")

    def forward(
        self,
        student: dict[str, dict[str, torch.Tensor]],
        teacher_full_logits: torch.Tensor,
        batch: dict[str, torch.Tensor],
        policy_names: list[str],
    ) -> dict[str, torch.Tensor]:
        if "full" not in student:
            raise ValueError("BagShift-v2 requires a full student view")
        labels = batch["label"]
        environments = batch["environment"]
        clean_per_sample = self._cross_entropy(student["full"]["logits"], labels)
        clean = clean_per_sample.mean()

        if not policy_names:
            zero = clean.new_zeros(())
            total = float(self.config.get("clean_weight", 1.0)) * clean
            return {
                "total": total,
                "clean": clean,
                "mean_policy": zero,
                "worst_policy": zero,
                "student_consistency": zero,
                "cvar": zero,
                "ema_consistency": zero,
                "mean_regret": zero,
            }

        policy_per_sample = torch.stack(
            [self._cross_entropy(student[name]["logits"], labels) for name in policy_names], dim=1
        )
        mean_policy = policy_per_sample.mean()
        worst_policy = policy_per_sample.max(dim=1).values.mean()

        temperature = float(self.config.get("consistency_temperature", 1.0))
        reference_probability = F.softmax(
            student["full"]["logits"].detach() / temperature, dim=-1
        )
        student_consistency_terms = []
        for name in policy_names:
            student_log_probability = F.log_softmax(
                student[name]["logits"] / temperature, dim=-1
            )
            student_consistency_terms.append(
                F.kl_div(
                    student_log_probability,
                    reference_probability,
                    reduction="batchmean",
                )
                * temperature**2
            )
        student_consistency = torch.stack(student_consistency_terms).mean()

        # Detaching the clean reference prevents the optimizer from reducing regret
        # by deliberately making the full-view prediction worse.
        regret = F.relu(policy_per_sample - clean_per_sample.detach().unsqueeze(1))
        group_regrets = []
        for environment in torch.unique(environments):
            members = environments == environment
            for policy_index in range(len(policy_names)):
                group_regrets.append(regret[members, policy_index].mean())
        grouped = torch.stack(group_regrets)
        tail_fraction = float(self.config.get("cvar_tail_fraction", 0.25))
        if not 0.0 < tail_fraction <= 1.0:
            raise ValueError("cvar_tail_fraction must be in (0, 1]")
        tail_count = max(1, math.ceil(tail_fraction * len(grouped)))
        cvar = torch.topk(grouped, tail_count).values.mean()

        ema_temperature = float(self.config.get("ema_temperature", 1.0))
        teacher_probability = F.softmax(
            teacher_full_logits.detach() / ema_temperature, dim=-1
        )
        consistency_terms = []
        for name in policy_names:
            student_log_probability = F.log_softmax(
                student[name]["logits"] / ema_temperature, dim=-1
            )
            consistency_terms.append(
                F.kl_div(student_log_probability, teacher_probability, reduction="batchmean")
                * ema_temperature**2
            )
        ema_consistency = torch.stack(consistency_terms).mean()

        total = (
            float(self.config.get("clean_weight", 1.0)) * clean
            + float(self.config.get("mean_policy_weight", 1.0)) * mean_policy
            + float(self.config.get("worst_policy_weight", 0.0)) * worst_policy
            + float(self.config.get("student_consistency_weight", 0.0)) * student_consistency
            + float(self.config.get("cvar_weight", 0.5)) * cvar
            + float(self.config.get("ema_consistency_weight", 0.2)) * ema_consistency
        )
        return {
            "total": total,
            "clean": clean,
            "mean_policy": mean_policy,
            "worst_policy": worst_policy,
            "student_consistency": student_consistency,
            "cvar": cvar,
            "ema_consistency": ema_consistency,
            "mean_regret": regret.mean(),
        }
