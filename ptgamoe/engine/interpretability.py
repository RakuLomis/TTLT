"""Intra-expert physical NGI / Uniform Lift / GCR and Mask-Preserving Stratified PFI."""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ptgamoe.data.flow_sampler import FlowCentricBatchSampler, aggregate_logits_by_flow_tensor
from ptgamoe.engine.trainer import _move_batch, compute_metrics_from_cm
from ptgamoe.models.ptg_moe import V2PacketEncoderWrapper

TAU_NGI = 0.2


def _softmax_temp(x: np.ndarray, tau: float = TAU_NGI) -> np.ndarray:
    z = (x - np.max(x)) / max(tau, 1e-6)
    e = np.exp(z)
    return e / np.maximum(e.sum(), 1e-12)


def _gcs_and_gcr(probs: np.ndarray) -> Tuple[float, float]:
    p = np.clip(probs, 1e-12, 1.0)
    gcs = float(-np.sum(p * np.log(p)))
    n = len(p)
    gcr = float(np.log(n) / max(gcs, 1e-12)) if n > 1 else 1.0
    return gcs, gcr


@torch.no_grad()
def _eval_fast(
    encoder: V2PacketEncoderWrapper,
    flow_head: nn.Module,
    loader: DataLoader,
    num_classes: int,
    device: torch.device,
    collect_weights: bool = False,
) -> Dict[str, Any]:
    encoder.eval()
    flow_head.eval()
    first_exp = encoder.encoder.gnn_expert_names[0]
    cm_pkt = np.zeros((num_classes, num_classes), dtype=np.int64)
    cm_jnt = np.zeros((num_classes, num_classes), dtype=np.int64)
    pkt_logits_all, exp_w_all = [], []
    ce_sum, n_info = 0.0, 0

    for cpu_b in loader:
        b = _move_batch(cpu_b, device)
        pkt_y = b[first_exp].y
        pkt_lg, _, carrier = encoder(b, return_packet_repr=True)
        if collect_weights and encoder.encoder._latest_expert_weights is not None:
            exp_w_all.append(encoder.encoder._latest_expert_weights.cpu().numpy())
        fl_lg, fl_y, _ = aggregate_logits_by_flow_tensor(
            pkt_lg, pkt_y, b["flow_ids"], num_classes,
            method="repr_logits_attn", packet_repr=carrier, packet_weighter=flow_head,
        )
        info_m = b["informative_mask"]
        if info_m.any():
            pl_i = pkt_lg[info_m].float()
            py_i = pkt_y[info_m]
            ce_sum += float(F.cross_entropy(pl_i, py_i, reduction="sum").item())
            n_info += int(py_i.numel())
            yt_p = py_i.cpu().numpy()
            yp_p = pl_i.argmax(dim=1).cpu().numpy()
            cm_pkt += np.bincount(yt_p * num_classes + yp_p, minlength=num_classes ** 2).reshape(num_classes, num_classes)
            pkt_logits_all.append(pl_i.cpu().numpy())

        yt_f = fl_y.cpu().numpy()
        yp_f = fl_lg.argmax(dim=1).cpu().numpy()
        cm_jnt += np.bincount(yt_f * num_classes + yp_f, minlength=num_classes ** 2).reshape(num_classes, num_classes)

    return {
        "pkt_f1": compute_metrics_from_cm(cm_pkt)["f1_macro"],
        "joint_f1": compute_metrics_from_cm(cm_jnt)["f1_macro"],
        "pkt_ce": ce_sum / max(n_info, 1),
        "pkt_logits": np.concatenate(pkt_logits_all, axis=0),
        "expert_weights": np.concatenate(exp_w_all, axis=0) if exp_w_all else None,
    }


def run_interpretability_audit(
    dataset_name: str,
    ds_test,
    raw_test: pd.DataFrame,
    models_by_seed: Dict[int, Tuple[V2PacketEncoderWrapper, nn.Module]],
    num_classes: int,
    out_dir: Path,
    *,
    num_permutations: int = 5,
    prefix_k: int = 64,
    device: torch.device,
) -> Dict[str, Any]:
    """Compute Intra-Expert Physical Lift L_{m,v}, GCR, and Mask-Preserving Stratified PFI."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    loader = DataLoader(
        ds_test,
        batch_sampler=FlowCentricBatchSampler(ds_test.flow_ids, prefix_k, 128, shuffle_flows=False),
        num_workers=0,
        collate_fn=ds_test.collate_from_index,
    )

    field_to_experts: Dict[str, List[str]] = {}
    for exp_name, ginfo in ds_test.expert_graphs.items():
        for fn in ginfo["real_nodes"]:
            field_to_experts.setdefault(fn, []).append(exp_name)

    n_pkts = len(raw_test)
    fids_pkt = ds_test.flow_ids.numpy()
    n_flows = max(len(np.unique(fids_pkt)), 1)
    obs_mask: Dict[str, np.ndarray] = {}
    cov_pkt: Dict[str, float] = {}
    cov_flow: Dict[str, float] = {}
    for fn in sorted(field_to_experts):
        m = raw_test[fn].astype(str).str.strip().ne("").to_numpy(dtype=bool) if fn in raw_test.columns else np.zeros(n_pkts, dtype=bool)
        obs_mask[fn] = m
        cov_pkt[fn] = float(m.mean())
        cov_flow[fn] = float(len(np.unique(fids_pkt[m])) / n_flows) if m.any() else 0.0

    tls_any = np.zeros(n_pkts, dtype=bool)
    for fn in field_to_experts:
        if fn.startswith("tls."):
            tls_any |= obs_mask[fn]

    field_rows, exp_rows = [], []
    base_by_seed = {}
    for seed, (enc, hd) in models_by_seed.items():
        base = _eval_fast(enc, hd, loader, num_classes, device, collect_weights=True)
        base_by_seed[seed] = base
        exp_names = list(enc.encoder.gnn_expert_names)
        w_all = base["expert_weights"]
        w_mean = w_all.mean(axis=0)
        w_ngi = _softmax_temp(w_mean, TAU_NGI)
        _, gcr_e = _gcs_and_gcr(w_ngi)
        w_tls = _softmax_temp(w_all[tls_any].mean(axis=0), TAU_NGI) if tls_any.any() else w_ngi
        w_bare = _softmax_temp(w_all[~tls_any].mean(axis=0), TAU_NGI) if (~tls_any).any() else w_ngi

        for ei, ename in enumerate(exp_names):
            exp_rows.append({
                "seed": seed,
                "expert": ename,
                "mean_gate": float(w_mean[ei]),
                "ngi_all": float(w_ngi[ei]),
                "ngi_tls": float(w_tls[ei]),
                "ngi_bare_tcp": float(w_bare[ei]),
                "layer_gcr": gcr_e,
            })

        for ename in exp_names:
            emod = enc.encoder.experts[ename]
            roles = ds_test.expert_graphs[ename]["node_roles"]
            g_raw = torch.sigmoid(emod.feature_mask_logits).detach().cpu().numpy()
            nodes = list(emod.node_fields)
            phys_idx = [i for i, n in enumerate(nodes) if roles.get(n) == "physical"]
            ngi_phys = _softmax_temp(g_raw[phys_idx], TAU_NGI)
            _, gcr_p = _gcs_and_gcr(ngi_phys)
            for pos, ni in enumerate(phys_idx):
                fname = nodes[ni]
                p_ngi = float(ngi_phys[pos])
                field_rows.append({
                    "seed": seed,
                    "expert": ename,
                    "target": fname,
                    "raw_gate_sigmoid": float(g_raw[ni]),
                    "within_expert_phys_ngi": p_ngi,
                    "uniform_lift": float(len(phys_idx) * p_ngi),
                    "expert_phys_gcr": gcr_p,
                    "pkt_coverage": cov_pkt[fname],
                    "flow_coverage": cov_flow[fname],
                })

    def _perm_once(flist: Tuple[str, ...], rng: np.random.Generator):
        saved = {}
        perm_cache: Dict[bytes, np.ndarray] = {}
        for fn in flist:
            oidx = np.flatnonzero(obs_mask[fn])
            if len(oidx) <= 1:
                continue
            kb = oidx.tobytes()
            if kb not in perm_cache:
                perm_cache[kb] = rng.permutation(len(oidx))
            src = torch.from_numpy(oidx[perm_cache[kb]]).long()
            dst = torch.from_numpy(oidx).long()
            for ename in field_to_experts[fn]:
                orig = ds_test.tensor_cache[ename][fn]
                saved[(ename, fn)] = orig
                cloned = orig.clone()
                if cloned.ndim == 2 and cloned.shape[1] == 2:
                    cloned[dst, 0] = orig[src, 0]
                else:
                    cloned[dst] = orig[src]
                ds_test.tensor_cache[ename][fn] = cloned
        return saved

    def _restore(saved):
        for (ename, fn), orig in saved.items():
            ds_test.tensor_cache[ename][fn] = orig

    pfi_rows = []
    for fi, fn in enumerate(sorted(field_to_experts)):
        for seed, (enc, hd) in models_by_seed.items():
            base = base_by_seed[seed]
            if obs_mask[fn].sum() <= 1:
                pfi_rows.append({"kind": "field", "target": fn, "seed": seed, "delta_pkt_f1_pp": 0.0, "delta_joint_f1_pp": 0.0, "logit_rms_shift": 0.0})
                continue
            dp, dj, dr = [], [], []
            for rep in range(num_permutations):
                rng = np.random.default_rng(100000 + seed * 997 + fi * 31 + rep)
                bak = _perm_once((fn,), rng)
                try:
                    ev = _eval_fast(enc, hd, loader, num_classes, device)
                finally:
                    _restore(bak)
                dp.append((base["pkt_f1"] - ev["pkt_f1"]) * 100.0)
                dj.append((base["joint_f1"] - ev["joint_f1"]) * 100.0)
                dr.append(float(np.sqrt(np.mean((ev["pkt_logits"] - base["pkt_logits"]) ** 2))))
            pfi_rows.append({"kind": "field", "target": fn, "seed": seed, "delta_pkt_f1_pp": float(np.mean(dp)), "delta_joint_f1_pp": float(np.mean(dj)), "logit_rms_shift": float(np.mean(dr))})

    for gi, (ename, ginfo) in enumerate(sorted(ds_test.expert_graphs.items())):
        active = tuple(f for f in sorted(ginfo["real_nodes"]) if obs_mask[f].sum() > 1)
        for seed, (enc, hd) in models_by_seed.items():
            base = base_by_seed[seed]
            dp, dj, dr = [], [], []
            for rep in range(num_permutations):
                rng = np.random.default_rng(500000 + seed * 997 + gi * 37 + rep)
                bak = _perm_once(active, rng)
                try:
                    ev = _eval_fast(enc, hd, loader, num_classes, device)
                finally:
                    _restore(bak)
                dp.append((base["pkt_f1"] - ev["pkt_f1"]) * 100.0)
                dj.append((base["joint_f1"] - ev["joint_f1"]) * 100.0)
                dr.append(float(np.sqrt(np.mean((ev["pkt_logits"] - base["pkt_logits"]) ** 2))))
            pfi_rows.append({"kind": "expert", "target": ename, "seed": seed, "delta_pkt_f1_pp": float(np.mean(dp)), "delta_joint_f1_pp": float(np.mean(dj)), "logit_rms_shift": float(np.mean(dr))})

    df_f = pd.DataFrame(field_rows).groupby(["expert", "target"], as_index=False).agg(
        raw_gate_mean=("raw_gate_sigmoid", "mean"),
        within_expert_phys_ngi_mean=("within_expert_phys_ngi", "mean"),
        uniform_lift_mean=("uniform_lift", "mean"),
        expert_phys_gcr=("expert_phys_gcr", "mean"),
        pkt_coverage=("pkt_coverage", "first"),
        flow_coverage=("flow_coverage", "first"),
    )
    df_pfi = pd.DataFrame(pfi_rows)
    f_merged = df_f.merge(
        df_pfi.loc[df_pfi["kind"] == "field"].groupby("target", as_index=False).agg(
            delta_pkt_f1_pp_mean=("delta_pkt_f1_pp", "mean"),
            delta_joint_f1_pp_mean=("delta_joint_f1_pp", "mean"),
            logit_rms_shift_mean=("logit_rms_shift", "mean"),
        ),
        on="target",
    ).sort_values(["expert", "uniform_lift_mean"], ascending=[True, False])
    f_merged.to_csv(out_dir / "field_ngi_vs_pfi_merged.csv", index=False)

    e_merged = (
        pd.DataFrame(exp_rows).groupby("expert", as_index=False).mean(numeric_only=True)
        .merge(
            df_pfi.loc[df_pfi["kind"] == "expert"].groupby("target", as_index=False).mean(numeric_only=True).rename(columns={"target": "expert"}),
            on="expert",
        )
        .sort_values("ngi_all", ascending=False)
    )
    e_merged.to_csv(out_dir / "expert_ngi_vs_pfi_merged.csv", index=False)

    if f_merged["delta_pkt_f1_pp_mean"].nunique() > 1 and f_merged["uniform_lift_mean"].nunique() > 1:
        sp_f = stats.spearmanr(f_merged["uniform_lift_mean"], f_merged["delta_pkt_f1_pp_mean"])
        sp_f_rho, sp_f_p = sp_f.statistic, sp_f.pvalue
    else:
        sp_f_rho, sp_f_p = float("nan"), float("nan")
    sp_e = stats.spearmanr(e_merged["ngi_all"], e_merged["logit_rms_shift"])
    xe = e_merged["ngi_all"].to_numpy(dtype=float)
    ye = e_merged["logit_rms_shift"].to_numpy(dtype=float)
    perms = [float(stats.spearmanr(xe, np.asarray(p)).statistic) for p in itertools.permutations(ye)]
    p_exact_two = float(np.mean([abs(r) >= abs(float(sp_e.statistic)) - 1e-12 for r in perms]))

    def _clean(v):
        f = float(v)
        return f if math.isfinite(f) else None

    summary = {
        "dataset": dataset_name,
        "num_physical_fields": int(len(f_merged)),
        "spearman_field_lift_vs_pkt_pfi": {"rho": _clean(sp_f_rho), "p_value": _clean(sp_f_p)},
        "spearman_expert_ngi_vs_pfi_rms": {"rho": _clean(sp_e.statistic), "p_exact_two_sided": _clean(p_exact_two)},
    }
    (out_dir / "interpretability_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
