"""Multi-task Focal Loss, router anti-collapse regularization, and field-gate entropy."""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Class-balanced Focal Loss (`-alpha_y * (1 - p_y)^gamma * log(p_y)`)."""

    def __init__(self, alpha: torch.Tensor | None = None, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = float(gamma)
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-ce)
        loss = ((1.0 - pt) ** self.gamma) * ce
        if self.alpha is not None:
            alpha = self.alpha.to(inputs.device, dtype=loss.dtype)
            loss = alpha[targets] * loss
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def compute_class_alpha(frame_train: pd.DataFrame, num_classes: int) -> torch.Tensor:
    """Inverse-square-root class weights fitted strictly on unique TRAIN flows."""
    counts = frame_train[["stream_id", "label_id"]].drop_duplicates("stream_id")["label_id"].value_counts()
    arr = counts.reindex(range(num_classes), fill_value=0).to_numpy(dtype=np.float64)
    vals = np.clip(np.sqrt(arr.sum() / (num_classes * np.maximum(arr, 1.0))), 0.1, 10.0)
    return torch.tensor(vals, dtype=torch.float32)


def field_gate_entropy(gates: Dict[str, torch.Tensor], ref_tensor: torch.Tensor) -> torch.Tensor:
    """Mean binary Shannon entropy over intra-expert sigmoid field gates."""
    if not gates:
        return ref_tensor.new_zeros((), dtype=torch.float32)
    eps = 1e-7
    total = ref_tensor.new_zeros((), dtype=torch.float32)
    for g in gates.values():
        gf = g.float().clamp(eps, 1.0 - eps)
        total = total + (-(gf * torch.log(gf) + (1.0 - gf) * torch.log(1.0 - gf))).mean()
    return total


def router_anticollapse_loss(
    router_logits: torch.Tensor,
    *,
    z_weight: float = 0.005,
    floor_weight: float = 0.50,
    floor_tau: float = 0.25,
) -> torch.Tensor:
    """Pre-sigmoid logit z-loss + batch utilization floor penalty preventing dead-expert saturation."""
    u = router_logits.float()
    g = torch.sigmoid(u)
    z_loss = (u ** 2).mean()
    floor_loss = F.relu(floor_tau - g.mean(dim=0)).pow(2).mean()
    return z_weight * z_loss + floor_weight * floor_loss
