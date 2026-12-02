"""Test-split evaluation, per-class breakdown, paired Bootstrap CIs, and inference latency."""
from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ptgamoe.engine.losses import FocalLoss
from ptgamoe.engine.trainer import _move_batch, compute_metrics_from_cm, run_one_epoch
from ptgamoe.models.ptg_moe import V2PacketEncoderWrapper


def compute_per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str]) -> List[Dict[str, Any]]:
    num_classes = len(class_names)
    cm = np.bincount(y_true * num_classes + y_pred, minlength=num_classes ** 2).reshape(num_classes, num_classes)
    rows = []
    for cid, cname in enumerate(class_names):
        tp = int(cm[cid, cid])
        sup = int(cm[cid, :].sum())
        pred = int(cm[:, cid].sum())
        p = tp / max(pred, 1) if pred > 0 else 0.0
        r = tp / max(sup, 1) if sup > 0 else 0.0
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        rows.append({
            "class_id": cid,
            "class_name": cname,
            "support": sup,
            "precision": round(p * 100.0, 2),
            "recall": round(r * 100.0, 2),
            "f1": round(f1 * 100.0, 2),
        })
    return rows


def evaluate_model_split(
    encoder: V2PacketEncoderWrapper,
    flow_head: nn.Module,
    loader: DataLoader,
    class_names: List[str],
    device: torch.device,
) -> Dict[str, Any]:
    num_classes = len(class_names)
    loss_fn = FocalLoss(gamma=2.0)
    ev = run_one_epoch(encoder, flow_head, loader, loss_fn, num_classes, device=device, optimizer=None)
    y_true = ev["flow_labels"]
    y_pred = ev["flow_logits"].argmax(axis=1)
    ev["per_class"] = compute_per_class_metrics(y_true, y_pred, class_names)
    return ev


def paired_bootstrap_ci_pp(
    y_true: np.ndarray,
    preds_ref_seeds: np.ndarray,
    preds_arm_seeds: np.ndarray,
    num_classes: int,
    *,
    n_draws: int = 4000,
    seed: int = 20261123,
) -> Tuple[float, float, float]:
    """Class-stratified paired Bootstrap 95% CI (in percentage points) across seed predictions."""
    n_seeds = preds_ref_seeds.shape[0]
    cls_buckets = [np.flatnonzero(y_true == c) for c in range(num_classes) if np.any(y_true == c)]
    rng = np.random.default_rng(seed)

    def _f1(yt: np.ndarray, yp: np.ndarray) -> float:
        cm = np.bincount(yt * num_classes + yp, minlength=num_classes ** 2).reshape(num_classes, num_classes)
        return compute_metrics_from_cm(cm)["f1_macro"]

    obs_pp = (
        np.mean([_f1(y_true, preds_arm_seeds[s]) for s in range(n_seeds)])
        - np.mean([_f1(y_true, preds_ref_seeds[s]) for s in range(n_seeds)])
    ) * 100.0

    diffs = np.empty(n_draws, dtype=np.float64)
    for b in range(n_draws):
        idx = np.concatenate([bkt[rng.integers(0, len(bkt), size=len(bkt))] for bkt in cls_buckets])
        yt_b = y_true[idx]
        d_s = sum(_f1(yt_b, preds_arm_seeds[s, idx]) - _f1(yt_b, preds_ref_seeds[s, idx]) for s in range(n_seeds))
        diffs[b] = (d_s / n_seeds) * 100.0
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return round(float(obs_pp), 2), round(float(lo), 2), round(float(hi), 2)


@torch.no_grad()
def benchmark_inference_latency(
    encoder: V2PacketEncoderWrapper,
    flow_head: nn.Module,
    dataset,
    *,
    num_classes: int,
    prefix_k: int = 64,
    batch_flows: int = 1,
    warmup_batches: int = 20,
    timed_batches: int = 100,
    device: torch.device,
) -> Dict[str, float]:
    """Measure Device-Forward and Prepared-to-Prediction latency (P50/P95 ms) and throughput (flow/s)."""
    from ptgamoe.data.flow_sampler import FlowCentricBatchSampler, aggregate_logits_by_flow_tensor

    encoder.eval()
    flow_head.eval()
    sampler = FlowCentricBatchSampler(dataset.flow_ids, prefix_k, batch_flows, shuffle_flows=False)
    raw_indices = list(sampler)
    if not raw_indices:
        raise ValueError("Dataset has zero flows for latency benchmarking")

    total_needed = warmup_batches + timed_batches
    cycled = [raw_indices[i % len(raw_indices)] for i in range(total_needed)]
    first_exp = encoder.encoder.gnn_expert_names[0]

    # 1. Prepared-to-Prediction (CPU collate + H2D + GPU forward + CPU argmax)
    prep_ms, flow_cnt = [], 0
    for step, idx_list in enumerate(cycled):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        batch = _move_batch(dataset.collate_from_index(idx_list), device)
        pkt_logits, _, carrier = encoder(batch, return_packet_repr=True)
        fl_logits, _, _ = aggregate_logits_by_flow_tensor(
            pkt_logits, batch[first_exp].y, batch["flow_ids"], num_classes,
            method="repr_logits_attn", packet_repr=carrier, packet_weighter=flow_head,
        )
        _ = fl_logits.argmax(dim=1).cpu()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = (time.perf_counter() - t0) * 1000.0
        if step >= warmup_batches:
            prep_ms.append(dt)
            flow_cnt += int(fl_logits.size(0))

    # 2. Device-Forward only (pre-staged batch on device)
    dev_ms = []
    for step, idx_list in enumerate(cycled):
        batch = _move_batch(dataset.collate_from_index(idx_list), device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        pkt_logits, _, carrier = encoder(batch, return_packet_repr=True)
        fl_logits, _, _ = aggregate_logits_by_flow_tensor(
            pkt_logits, batch[first_exp].y, batch["flow_ids"], num_classes,
            method="repr_logits_attn", packet_repr=carrier, packet_weighter=flow_head,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = (time.perf_counter() - t0) * 1000.0
        if step >= warmup_batches:
            dev_ms.append(dt)

    return {
        "batch_flows": batch_flows,
        "device_forward_p50_ms": round(float(np.percentile(dev_ms, 50)), 3),
        "device_forward_p95_ms": round(float(np.percentile(dev_ms, 95)), 3),
        "device_forward_flows_per_s": round(float(flow_cnt / (sum(dev_ms) / 1000.0)), 2),
        "prepared_to_pred_p50_ms": round(float(np.percentile(prep_ms, 50)), 3),
        "prepared_to_pred_p95_ms": round(float(np.percentile(prep_ms, 95)), 3),
        "prepared_to_pred_flows_per_s": round(float(flow_cnt / (sum(prep_ms) / 1000.0)), 2),
    }
