"""Flow-centric batch sampler and GPU scatter-based packet-to-flow logit aggregation."""
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Sampler


class FlowCentricBatchSampler(Sampler[List[int]]):
    """Yield flat packet-index batches grouped by flow (`flows_per_batch` flows, each capped at `packets_per_flow`)."""

    def __init__(
        self,
        flow_ids: torch.Tensor,
        packets_per_flow: int,
        flows_per_batch: int,
        shuffle_flows: bool = True,
        drop_last: bool = False,
        seed: Optional[int] = None,
    ):
        if flow_ids.ndim != 1:
            raise ValueError("flow_ids must be a 1D tensor")
        self.packets_per_flow = max(1, int(packets_per_flow))
        self.flows_per_batch = max(1, int(flows_per_batch))
        self.shuffle_flows = bool(shuffle_flows)
        self.drop_last = bool(drop_last)
        self._seed = seed
        self._epoch = 0

        flow_to_indices: Dict[int, List[int]] = {}
        for idx, fid in enumerate(flow_ids.tolist()):
            flow_to_indices.setdefault(int(fid), []).append(idx)

        self._flow_chunks: List[List[int]] = [
            idxs[: self.packets_per_flow] for idxs in flow_to_indices.values() if idxs
        ]

    def __iter__(self):
        order = list(range(len(self._flow_chunks)))
        if self.shuffle_flows:
            if self._seed is not None:
                rng = random.Random(self._seed + self._epoch)
                self._epoch += 1
                rng.shuffle(order)
            else:
                random.shuffle(order)
        step = self.flows_per_batch
        for start in range(0, len(order), step):
            end = min(start + step, len(order))
            if self.drop_last and (end - start) < step:
                continue
            flat: List[int] = []
            for i in order[start:end]:
                flat.extend(self._flow_chunks[i])
            if flat:
                yield flat

    def __len__(self) -> int:
        n = len(self._flow_chunks)
        if n == 0:
            return 0
        if self.drop_last:
            return n // self.flows_per_batch
        return (n + self.flows_per_batch - 1) // self.flows_per_batch


def aggregate_logits_by_flow_tensor(
    packet_logits: torch.Tensor,
    packet_labels: torch.Tensor,
    flow_ids: torch.Tensor,
    num_classes: int,
    method: str = "repr_logits_attn",
    packet_repr: Any = None,
    packet_weighter: Optional[nn.Module] = None,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Aggregate packet representations/logits into flow-level logits `[N_flows, C]`."""
    if packet_logits.ndim != 2 or packet_labels.ndim != 1 or flow_ids.ndim != 1:
        raise ValueError("Invalid tensor shapes for flow aggregation")
    if packet_logits.size(0) != packet_labels.size(0) or packet_logits.size(0) != flow_ids.size(0):
        raise ValueError("packet_logits, packet_labels, and flow_ids must share length N")

    unique_flow_ids, inverse = torch.unique(flow_ids, sorted=False, return_inverse=True)
    n_flows = int(unique_flow_ids.numel())
    if n_flows == 0:
        return (
            torch.empty((0, num_classes), device=packet_logits.device, dtype=packet_logits.dtype),
            torch.empty((0,), device=packet_labels.device, dtype=packet_labels.dtype),
            0,
        )

    if method == "repr_logits_attn":
        if packet_weighter is None or packet_repr is None:
            raise RuntimeError("packet_weighter and packet_repr are required for repr_logits_attn")
        flow_logits = packet_weighter.forward_grouped(
            packet_repr=packet_repr,
            packet_logits=packet_logits,
            inverse_flow_index=inverse,
            num_flows=n_flows,
        )
        label_min = torch.full((n_flows,), int(num_classes), dtype=torch.long, device=packet_labels.device)
        label_max = torch.full((n_flows,), -1, dtype=torch.long, device=packet_labels.device)
        label_min.scatter_reduce_(0, inverse, packet_labels.long(), reduce="amin", include_self=True)
        label_max.scatter_reduce_(0, inverse, packet_labels.long(), reduce="amax", include_self=True)
        inconsistent = int((label_min != label_max).sum().item())
        return flow_logits, label_min.long(), inconsistent

    values = packet_logits if method == "mean_logits" else torch.softmax(packet_logits, dim=1)
    flow_logits = torch.zeros((n_flows, num_classes), device=values.device, dtype=values.dtype)
    flow_logits.index_add_(0, inverse, values)
    counts = torch.bincount(inverse, minlength=n_flows).to(values.dtype).unsqueeze(1).clamp_min(1.0)
    flow_logits = flow_logits / counts

    onehot = F.one_hot(packet_labels, num_classes=num_classes).to(torch.long)
    lcounts = torch.zeros((n_flows, num_classes), device=packet_labels.device, dtype=torch.long)
    lcounts.index_add_(0, inverse, onehot)
    flow_labels = torch.argmax(lcounts, dim=1).long()
    inconsistent = int((lcounts.gt(0).sum(dim=1) > 1).sum().item())
    return flow_logits, flow_labels, inconsistent
