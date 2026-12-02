"""End-to-end stabilized training loop with validation-only early stopping."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from ptgamoe.data.flow_sampler import aggregate_logits_by_flow_tensor
from ptgamoe.engine.losses import FocalLoss, field_gate_entropy, router_anticollapse_loss
from ptgamoe.models.ptg_moe import V2PacketEncoderWrapper


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = not deterministic
        torch.backends.cudnn.deterministic = deterministic


def _move_batch(obj: Any, device: torch.device) -> Any:
    if hasattr(obj, "to"):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: _move_batch(v, device) for k, v in obj.items()}
    return obj


def compute_metrics_from_cm(cm: np.ndarray) -> Dict[str, float]:
    cm_f = cm.astype(np.float64)
    total = max(cm_f.sum(), 1.0)
    tp = np.diag(cm_f)
    sup = cm_f.sum(axis=1)
    pred = cm_f.sum(axis=0)
    prec = np.where(pred > 0, tp / np.maximum(pred, 1.0), 0.0)
    rec = np.where(sup > 0, tp / np.maximum(sup, 1.0), 0.0)
    denom = prec + rec
    f1 = np.where(denom > 0, 2.0 * prec * rec / np.maximum(denom, 1e-15), 0.0)
    return {
        "accuracy": float(tp.sum() / total),
        "precision_macro": float(prec.mean()),
        "recall_macro": float(rec.mean()),
        "f1_macro": float(f1.mean()),
    }


def make_stabilized_optimizer(
    encoder: nn.Module,
    flow_head: nn.Module,
    *,
    scale_mode: str = "joint",
    enc_lr: float = 8.5e-4,
    router_lr: float = 3.0e-4,
) -> torch.optim.Optimizer:
    stage_lr = 6.0e-4 if scale_mode == "joint" else 9.0e-4
    stage_wd = 4.5e-4 if scale_mode == "joint" else 1e-4

    decay_enc, no_decay_enc = [], []
    decay_router, no_decay_router = [], []
    decay_stage, no_decay_stage = [], []
    seen = set()

    for prefix, mod in (("enc", encoder), ("head", flow_head)):
        for name, p in mod.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            is_nd = (
                p.ndim <= 1
                or name.endswith(".bias")
                or any(k in name for k in ("missing_token", "pos_emb", "feature_mask_logits", "abstract_node_embeddings", "freqs"))
            )
            in_stage = prefix == "head" and ("stage_head" in name or "stage_net" in name)
            in_router = prefix == "enc" and "gating_network" in name
            if in_stage:
                (no_decay_stage if is_nd else decay_stage).append(p)
            elif in_router:
                (no_decay_router if is_nd else decay_router).append(p)
            else:
                (no_decay_enc if is_nd else decay_enc).append(p)

    groups = [
        {"params": decay_enc, "lr": enc_lr, "base_lr": enc_lr, "weight_decay": 1e-4},
        {"params": no_decay_enc, "lr": enc_lr, "base_lr": enc_lr, "weight_decay": 0.0},
    ]
    if decay_router:
        groups.append({"params": decay_router, "lr": router_lr, "base_lr": router_lr, "weight_decay": 1e-3})
    if no_decay_router:
        groups.append({"params": no_decay_router, "lr": router_lr, "base_lr": router_lr, "weight_decay": 0.0})
    if decay_stage:
        groups.append({"params": decay_stage, "lr": stage_lr, "base_lr": stage_lr, "weight_decay": stage_wd})
    if no_decay_stage:
        groups.append({"params": no_decay_stage, "lr": stage_lr, "base_lr": stage_lr, "weight_decay": 0.0})
    return torch.optim.AdamW(groups)


def set_epoch_lr(optimizer: torch.optim.Optimizer, epoch: int, max_epochs: int, warmup_epochs: int = 5) -> None:
    if epoch <= warmup_epochs:
        mult = 0.20 + 0.80 * (epoch - 1) / max(warmup_epochs - 1, 1)
        for g in optimizer.param_groups:
            g["lr"] = g["base_lr"] * mult
    else:
        progress = (epoch - warmup_epochs) / max(max_epochs - warmup_epochs, 1)
        cos_factor = 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
        for g in optimizer.param_groups:
            g["lr"] = 1e-5 + (g["base_lr"] - 1e-5) * cos_factor


def run_one_epoch(
    encoder: V2PacketEncoderWrapper,
    flow_head: nn.Module,
    loader: Iterable[Mapping[str, Any]],
    loss_fn: nn.Module,
    num_classes: int,
    *,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: int = 1,
    accumulation_steps: int = 2,
    packet_aux_weight: float = 0.35,
    branch_aux_weight: float = 0.70,
    router_z_weight: float = 0.005,
    router_floor_weight: float = 0.50,
    router_floor_tau: float = 0.25,
    entropy_weight: float = 1e-5,
) -> Dict[str, Any]:
    training = optimizer is not None
    encoder.train(training)
    flow_head.train(training)

    if hasattr(flow_head, "only_pkt_prob"):
        flow_head.only_pkt_prob = 0.45 if epoch <= 5 else 0.22
        flow_head.only_stage_prob = 0.10 if epoch <= 5 else 0.18

    captured_router: List[torch.Tensor] = []
    hook_handle = None
    gating_net = getattr(encoder.encoder, "gating_network", None)
    if training and gating_net is not None:
        hook_handle = gating_net.register_forward_hook(lambda _m, _i, out: captured_router.append(out))

    t0 = time.perf_counter()
    params = list({id(p): p for m in (encoder, flow_head) for p in m.parameters() if p.requires_grad}.values())
    cm_joint = np.zeros((num_classes, num_classes), dtype=np.int64)
    cm_pkt = np.zeros((num_classes, num_classes), dtype=np.int64)
    cm_stage = np.zeros((num_classes, num_classes), dtype=np.int64)
    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    all_fids: List[np.ndarray] = []
    total_loss = 0.0
    total_flows = 0
    has_branches = False
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    try:
        it = iter(loader)
        with torch.set_grad_enabled(training):
            while True:
                group = []
                for _ in range(accumulation_steps if training else 1):
                    try:
                        b = next(it)
                    except StopIteration:
                        break
                    uf = b["flow_ids"].unique(sorted=False)
                    info_cnt = int(b["informative_mask"].sum().item()) if "informative_mask" in b else int(b["flow_ids"].numel())
                    group.append((b, int(uf.numel()), info_cnt))
                if not group:
                    break

                logical_flows = sum(x[1] for x in group)
                logical_info = sum(x[2] for x in group)
                if training:
                    assert optimizer is not None
                    optimizer.zero_grad(set_to_none=True)

                for cpu_b, m_flows, m_info in group:
                    captured_router.clear()
                    batch = _move_batch(cpu_b, device)
                    first_exp = encoder.encoder.gnn_expert_names[0]
                    pkt_labels = batch[first_exp].y

                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        pkt_logits, gates, carrier = encoder(batch, return_packet_repr=True)
                        flow_logits, flow_labels, incons = aggregate_logits_by_flow_tensor(
                            pkt_logits,
                            pkt_labels,
                            batch["flow_ids"],
                            num_classes,
                            method="repr_logits_attn",
                            packet_repr=carrier,
                            packet_weighter=flow_head,
                        )
                        if incons > 0:
                            raise ValueError("Mixed class labels inside a single flow")

                        f_loss = loss_fn(flow_logits.float(), flow_labels)
                        b_pair = getattr(flow_head, "last_branch_logits", None)
                        if b_pair is not None and branch_aux_weight > 0.0:
                            z_pkt, z_stage = b_pair
                            b_loss = 0.65 * loss_fn(z_pkt.float(), flow_labels) + 0.35 * loss_fn(z_stage.float(), flow_labels)
                            flow_obj = f_loss + branch_aux_weight * b_loss
                        else:
                            flow_obj = f_loss

                        info_m = batch.get("informative_mask")
                        if info_m is not None and info_m.any() and logical_info > 0:
                            p_loss = loss_fn(pkt_logits[info_m].float(), pkt_labels[info_m])
                            pkt_frac = m_info / max(logical_info, 1)
                        else:
                            p_loss = pkt_logits.new_zeros((), dtype=torch.float32)
                            pkt_frac = 0.0

                        r_reg = (
                            router_anticollapse_loss(
                                captured_router[-1],
                                z_weight=router_z_weight,
                                floor_weight=router_floor_weight,
                                floor_tau=router_floor_tau,
                            )
                            if (training and captured_router)
                            else pkt_logits.new_zeros((), dtype=torch.float32)
                        )
                        ent = field_gate_entropy(gates, pkt_logits)
                        flow_frac = m_flows / max(logical_flows, 1)
                        obj = flow_frac * (flow_obj + r_reg + entropy_weight * ent) + packet_aux_weight * pkt_frac * p_loss

                    if training:
                        obj.backward()

                    with torch.no_grad():
                        total_loss += float(f_loss.item()) * m_flows
                        total_flows += m_flows
                        yt = flow_labels.detach().cpu().numpy()
                        lg = flow_logits.detach().float().cpu().numpy()
                        yp = lg.argmax(axis=1)
                        cm_joint += np.bincount(yt * num_classes + yp, minlength=num_classes ** 2).reshape(num_classes, num_classes)
                        uf_cpu = batch["flow_ids"].unique(sorted=False).detach().cpu().numpy()
                        all_logits.append(lg)
                        all_labels.append(yt)
                        all_fids.append(uf_cpu)

                        if b_pair is not None:
                            has_branches = True
                            yp_p = b_pair[0].detach().argmax(dim=1).cpu().numpy()
                            yp_s = b_pair[1].detach().argmax(dim=1).cpu().numpy()
                            cm_pkt += np.bincount(yt * num_classes + yp_p, minlength=num_classes ** 2).reshape(num_classes, num_classes)
                            cm_stage += np.bincount(yt * num_classes + yp_s, minlength=num_classes ** 2).reshape(num_classes, num_classes)

                if training:
                    torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
                    optimizer.step()
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    metrics = compute_metrics_from_cm(cm_joint)
    metrics["flow_loss"] = total_loss / max(total_flows, 1)
    metrics["elapsed_sec"] = time.perf_counter() - t0
    if has_branches:
        metrics["pkt_branch_f1_macro"] = compute_metrics_from_cm(cm_pkt)["f1_macro"]
        metrics["stage_branch_f1_macro"] = compute_metrics_from_cm(cm_stage)["f1_macro"]
    metrics["flow_logits"] = np.concatenate(all_logits, axis=0) if all_logits else np.empty((0, num_classes), dtype=np.float32)
    metrics["flow_labels"] = np.concatenate(all_labels, axis=0) if all_labels else np.empty((0,), dtype=np.int64)
    metrics["flow_ids"] = np.concatenate(all_fids, axis=0) if all_fids else np.empty((0,), dtype=np.int64)
    return metrics


def train_single_seed(
    encoder: V2PacketEncoderWrapper,
    flow_head: nn.Module,
    loaders: Mapping[str, Any],
    *,
    class_alpha: torch.Tensor,
    num_classes: int,
    seed: int,
    scale_mode: str = "joint",
    max_epochs: int = 80,
    patience: int = 18,
    enc_lr: float = 8.5e-4,
    router_lr: float = 3.0e-4,
    device: torch.device,
    save_ckpt_path: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Train one seed with VAL-only early stopping, then evaluate the locked TEST split once."""
    set_seed(seed)
    loss_fn = FocalLoss(alpha=class_alpha, gamma=2.0)
    optimizer = make_stabilized_optimizer(encoder, flow_head, scale_mode=scale_mode, enc_lr=enc_lr, router_lr=router_lr)

    best_val_f1 = -1.0
    best_epoch = 0
    best_enc_state = copy.deepcopy(encoder.state_dict())
    best_head_state = copy.deepcopy(flow_head.state_dict())
    best_val_metrics: Dict[str, Any] = {}
    no_improve = 0
    history = []

    p_aux_w = 0.0 if scale_mode == "stage_only" else 0.35
    b_aux_w = 0.70 if scale_mode == "joint" else 0.0

    for ep in range(1, max_epochs + 1):
        set_epoch_lr(optimizer, ep, max_epochs=max_epochs, warmup_epochs=min(5, max_epochs))
        tr_m = run_one_epoch(
            encoder, flow_head, loaders["train"], loss_fn, num_classes,
            device=device, optimizer=optimizer, epoch=ep,
            packet_aux_weight=p_aux_w, branch_aux_weight=b_aux_w,
        )
        va_m = run_one_epoch(
            encoder, flow_head, loaders["validation"], loss_fn, num_classes,
            device=device, optimizer=None, epoch=ep,
            packet_aux_weight=p_aux_w, branch_aux_weight=b_aux_w,
        )
        history.append({
            "epoch": ep,
            "train_f1": round(tr_m["f1_macro"] * 100, 2),
            "val_f1": round(va_m["f1_macro"] * 100, 2),
            "sec": round(tr_m["elapsed_sec"], 2),
        })
        print(
            f"  [Seed {seed} | Ep {ep:02d}/{max_epochs}] "
            f"Train F1={tr_m['f1_macro']*100:.2f}% | Val F1={va_m['f1_macro']*100:.2f}% ({tr_m['elapsed_sec']:.1f}s)",
            flush=True,
        )
        if va_m["f1_macro"] > best_val_f1 + 1e-6:
            best_val_f1 = va_m["f1_macro"]
            best_epoch = ep
            best_val_metrics = va_m
            best_enc_state = copy.deepcopy({k: v.cpu() for k, v in encoder.state_dict().items()})
            best_head_state = copy.deepcopy({k: v.cpu() for k, v in flow_head.state_dict().items()})
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  [Seed {seed}] Early stop at epoch {ep} (best epoch {best_epoch}, Val F1={best_val_f1*100:.2f}%)", flush=True)
                break

    encoder.load_state_dict(best_enc_state)
    flow_head.load_state_dict(best_head_state)
    te_m = run_one_epoch(
        encoder, flow_head, loaders["test"], loss_fn, num_classes,
        device=device, optimizer=None, epoch=best_epoch,
        packet_aux_weight=p_aux_w, branch_aux_weight=b_aux_w,
    )

    if save_ckpt_path is not None:
        save_ckpt_path = Path(save_ckpt_path)
        save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "seed": seed,
                "best_epoch": best_epoch,
                "encoder_state_dict": best_enc_state,
                "flow_head_state_dict": best_head_state,
                "val_f1_macro": best_val_f1,
                "test_f1_macro": te_m["f1_macro"],
            },
            save_ckpt_path,
        )

    summary = {
        "seed": seed,
        "best_epoch": best_epoch,
        "val_accuracy": best_val_metrics["accuracy"],
        "val_f1_macro": best_val_metrics["f1_macro"],
        "test_accuracy": te_m["accuracy"],
        "test_f1_macro": te_m["f1_macro"],
        "test_pkt_branch_f1": te_m.get("pkt_branch_f1_macro"),
        "test_stage_branch_f1": te_m.get("stage_branch_f1_macro"),
        "history": history,
    }
    return summary, te_m
