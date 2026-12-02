"""Decoupled dual-scale flow readout heads (`DirectionAwarePacketPoolHead` + `DirectionalPLEStageHead`)."""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ptgamoe.models.ptg_moe import HierarchicalMoE, V2PacketCarrier, V2PacketEncoderWrapper


class QuantilePLE(nn.Module):
    """Parameter-free Piecewise Linear Encoding fitted strictly on TRAIN quantiles."""

    def __init__(self, num_features: int, num_bins: int = 8):
        super().__init__()
        self.num_features = int(num_features)
        self.num_bins = int(num_bins)
        self.register_buffer("edges_low", torch.zeros(1, num_features, num_bins))
        self.register_buffer("inv_width", torch.ones(1, num_features, num_bins))
        self.register_buffer("is_wide", torch.ones(1, num_features, num_bins, dtype=torch.bool))
        self.register_buffer("feat_mean", torch.zeros(1, num_features))
        self.register_buffer("feat_scale", torch.ones(1, num_features))

    @torch.no_grad()
    def fit(self, x_train: np.ndarray) -> "QuantilePLE":
        x64 = np.asarray(x_train, dtype=np.float64)
        qs = np.linspace(0.0, 100.0, self.num_bins + 1)
        knots = np.percentile(x64, qs, axis=0)
        low, high = knots[:-1].T, knots[1:].T
        width = high - low
        wide = width >= 1e-5
        safe_inv = np.where(wide, 1.0 / np.maximum(width, 1e-5), 0.0)
        mean = x64.mean(axis=0)
        scale = np.maximum(x64.std(axis=0), 1e-2)

        dev = self.edges_low.device
        self.edges_low.copy_(torch.from_numpy(low.astype(np.float32)).unsqueeze(0).to(dev))
        self.inv_width.copy_(torch.from_numpy(safe_inv.astype(np.float32)).unsqueeze(0).to(dev))
        self.is_wide.copy_(torch.from_numpy(wide).unsqueeze(0).to(dev))
        self.feat_mean.copy_(torch.from_numpy(mean.astype(np.float32)).unsqueeze(0).to(dev))
        self.feat_scale.copy_(torch.from_numpy(scale.astype(np.float32)).unsqueeze(0).to(dev))
        return self

    @property
    def output_dim(self) -> int:
        return self.num_features * (self.num_bins + 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        z = ((xf - self.feat_mean) / self.feat_scale).clamp(-10.0, 10.0)
        diff = xf.unsqueeze(-1) - self.edges_low
        linear_bins = (diff * self.inv_width).clamp(0.0, 1.0)
        step_bins = (diff > 0.0).to(xf.dtype)
        ple = torch.where(self.is_wide, linear_bins, step_bins).reshape(xf.size(0), -1)
        return torch.cat([z, ple], dim=-1)


class GatedResidualBlock(nn.Module):
    """Pre-LN GEGLU Residual Block with zero-initialized output projection."""

    def __init__(self, dim: int, dropout: float = 0.25):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(dim, dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, v = self.fc1(self.norm(x)).chunk(2, dim=-1)
        return x + self.fc2(self.drop(u * F.gelu(v)))


class DirectionalStageSequenceBlock(nn.Module):
    """Masked 4-head self-attention + local 1D temporal convolution over 9 ordered stages."""

    def __init__(self, stage_dim: int, hidden_dim: int = 64, num_stages: int = 9, dropout: float = 0.2):
        super().__init__()
        self.num_stages = int(num_stages)
        self.hidden_dim = int(hidden_dim)
        self.register_buffer("stage_mean", torch.zeros(1, 1, stage_dim))
        self.register_buffer("stage_scale", torch.ones(1, 1, stage_dim))

        self.in_proj = nn.Sequential(nn.Linear(stage_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.pos_emb = nn.Parameter(torch.zeros(1, num_stages, hidden_dim))
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads=4, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.out_proj = nn.Sequential(
            nn.Flatten(),
            nn.LayerNorm(num_stages * hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(num_stages * hidden_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )

    @torch.no_grad()
    def fit_stage_stats(self, stage_x: np.ndarray, stage_mask: np.ndarray) -> None:
        valid = stage_x[stage_mask]
        mean = valid.mean(axis=0).astype(np.float32)
        scale = np.maximum(valid.std(axis=0), 1e-2).astype(np.float32)
        dev = self.stage_mean.device
        self.stage_mean.copy_(torch.from_numpy(mean).view(1, 1, -1).to(dev))
        self.stage_scale.copy_(torch.from_numpy(scale).view(1, 1, -1).to(dev))

    def forward(self, stage_x: torch.Tensor, stage_mask: torch.Tensor) -> torch.Tensor:
        z = ((stage_x.float() - self.stage_mean) / self.stage_scale).clamp(-10.0, 10.0)
        z = z.masked_fill(~stage_mask.unsqueeze(-1), 0.0)
        h = (self.in_proj(z) + self.pos_emb).masked_fill(~stage_mask.unsqueeze(-1), 0.0)

        h_norm = self.norm1(h)
        attn_out, _ = self.attn(h_norm, h_norm, h_norm, key_padding_mask=~stage_mask, need_weights=False)
        h = (h + attn_out).masked_fill(~stage_mask.unsqueeze(-1), 0.0)

        conv_out = F.gelu(self.conv(h.transpose(1, 2)).transpose(1, 2))
        h = (h + self.ffn(self.norm2(h)) + 0.5 * conv_out).masked_fill(~stage_mask.unsqueeze(-1), 0.0)
        return self.out_proj(h)


class DirectionalPLEStageHead(nn.Module):
    """Flow-stage classifier combining 9-stage sequence attention/conv with 8-bin Quantile-PLE."""

    def __init__(
        self,
        stage_dim: int,
        summary_dim: int,
        num_classes: int,
        ple_bins: int = 8,
        hidden_dim: int = 192,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.stage_encoder = DirectionalStageSequenceBlock(stage_dim, hidden_dim=64, dropout=dropout * 0.8)
        self.ple = QuantilePLE(summary_dim, num_bins=ple_bins)
        self.summary_in_drop = nn.Dropout(dropout * 0.6)
        self.summary_proj = nn.Sequential(
            nn.Linear(self.ple.output_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res1 = GatedResidualBlock(hidden_dim, dropout=dropout)
        self.res2 = GatedResidualBlock(hidden_dim, dropout=dropout)

        fusion_dim = 128 + hidden_dim
        self.classifier = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout * 0.8),
            nn.Linear(128, num_classes),
        )

    @torch.no_grad()
    def fit_train(self, stage_x: np.ndarray, stage_mask: np.ndarray, summary_x: np.ndarray) -> "DirectionalPLEStageHead":
        self.stage_encoder.fit_stage_stats(stage_x, stage_mask)
        self.ple.fit(summary_x)
        return self

    def forward(self, stage_x: torch.Tensor, stage_mask: torch.Tensor, summary_x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=stage_x.device.type, enabled=False):
            s_feat = self.stage_encoder(stage_x.float(), stage_mask)
            p_in = self.summary_in_drop(self.ple(summary_x.float()))
            p_feat = self.res2(self.res1(self.summary_proj(p_in)))
            return self.classifier(torch.cat([s_feat, p_feat], dim=-1))


class DirectionAwarePacketPoolHead(nn.Module):
    """Five-view direction- and prefix-aware packet pooling head (`5 x 64 = 320` dims)."""

    def __init__(self, repr_dim: int = 128, hidden_dim: int = 64, num_classes: int = 26, dropout: float = 0.15):
        super().__init__()
        self.repr_ln = nn.LayerNorm(repr_dim)
        self.dir_proj = nn.Linear(3, repr_dim, bias=False)
        nn.init.normal_(self.dir_proj.weight, mean=0.0, std=0.02)

        self.pkt_mlp = nn.Sequential(
            nn.Linear(repr_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        pool_dim = hidden_dim * 5
        self.flow_classifier = nn.Sequential(
            nn.LayerNorm(pool_dim),
            nn.Dropout(dropout),
            nn.Linear(pool_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, num_classes),
        )

    @staticmethod
    def _masked_amax(h: torch.Tensor, inverse: torch.Tensor, mask: torch.Tensor, num_flows: int) -> torch.Tensor:
        out = torch.full((num_flows, h.size(1)), float("-inf"), dtype=h.dtype, device=h.device)
        if mask.any():
            idx = inverse[mask].unsqueeze(-1).expand(-1, h.size(1))
            out.scatter_reduce_(0, idx, h[mask], reduce="amax", include_self=True)
        inf_rows = torch.isinf(out)
        if inf_rows.any():
            out = out.masked_fill(inf_rows, 0.0)
        return out

    def forward_grouped(
        self,
        packet_repr: torch.Tensor,
        packet_dir: torch.Tensor,
        packet_rank: torch.Tensor,
        inverse_flow_index: torch.Tensor,
        num_flows: int,
    ) -> torch.Tensor:
        with torch.autocast(device_type=packet_repr.device.type, enabled=False):
            r = self.repr_ln(packet_repr.float())
            pos_ctx = torch.cat([
                packet_dir.float().unsqueeze(-1),
                torch.log1p(packet_rank.float().clamp_min(0.0)).unsqueeze(-1) / np.log(65.0),
                (packet_rank < 8).float().unsqueeze(-1),
            ], dim=-1)
            h = self.pkt_mlp(r + self.dir_proj(pos_ctx))

            inv = inverse_flow_index.long()
            all_mask = torch.ones(h.size(0), dtype=torch.bool, device=h.device)
            max_all = self._masked_amax(h, inv, all_mask, num_flows)
            max_pos = self._masked_amax(h, inv, packet_dir > 0, num_flows)
            max_neg = self._masked_amax(h, inv, packet_dir < 0, num_flows)
            max_early = self._masked_amax(h, inv, packet_rank < 8, num_flows)

            sum_all = torch.zeros((num_flows, h.size(1)), dtype=h.dtype, device=h.device)
            sum_all.index_add_(0, inv, h)
            cnt = torch.bincount(inv, minlength=num_flows).clamp_min(1).to(h.dtype).unsqueeze(-1)
            mean_all = sum_all / cnt
            return self.flow_classifier(torch.cat([max_all, max_pos, max_neg, max_early, mean_all], dim=-1))


class DualBranchJointHead(nn.Module):
    """Decoupled dual-scale head: stochastic modality dropout in training, exact logit sum at inference."""

    def __init__(
        self,
        packet_pool_head: DirectionAwarePacketPoolHead,
        stage_head: DirectionalPLEStageHead,
        only_pkt_prob: float = 0.22,
        only_stage_prob: float = 0.18,
    ):
        super().__init__()
        self.packet_pool_head = packet_pool_head
        self.stage_head = stage_head
        self.only_pkt_prob = float(only_pkt_prob)
        self.only_stage_prob = float(only_stage_prob)
        self.last_branch_logits: Tuple[torch.Tensor, torch.Tensor] | None = None

    def forward_grouped(
        self,
        packet_repr: V2PacketCarrier,
        packet_logits: torch.Tensor,
        inverse_flow_index: torch.Tensor,
        num_flows: int,
    ) -> torch.Tensor:
        _ = packet_logits
        z_pkt = self.packet_pool_head.forward_grouped(
            packet_repr.packets,
            packet_repr.packet_dir,
            packet_repr.packet_rank,
            inverse_flow_index,
            num_flows,
        )
        codes = packet_repr.flow_ids.new_zeros(num_flows).scatter_reduce_(
            0, inverse_flow_index, packet_repr.flow_ids, reduce="amax", include_self=False
        )
        rows = torch.searchsorted(codes.sort().values, codes)
        assert packet_repr.summary_x is not None
        z_stage = self.stage_head(
            packet_repr.stage_x[rows],
            packet_repr.stage_mask[rows],
            packet_repr.summary_x[rows],
        )
        self.last_branch_logits = (z_pkt, z_stage)

        if self.training and (self.only_pkt_prob + self.only_stage_prob) > 0.0:
            u = torch.rand((num_flows, 1), device=z_pkt.device)
            only_pkt = u < self.only_pkt_prob
            only_stg = (u >= self.only_pkt_prob) & (u < (self.only_pkt_prob + self.only_stage_prob))
            return torch.where(only_pkt, 2.0 * z_pkt, torch.where(only_stg, 2.0 * z_stage, z_pkt + z_stage))
        return z_pkt + z_stage


class PacketOnlyHead(nn.Module):
    """Standalone `Packet-Branch-Only` readout head (`z_pkt` without Stage-PLE)."""

    def __init__(self, packet_pool_head: DirectionAwarePacketPoolHead):
        super().__init__()
        self.packet_pool_head = packet_pool_head
        self.last_branch_logits = None

    def forward_grouped(
        self,
        packet_repr: V2PacketCarrier,
        packet_logits: torch.Tensor,
        inverse_flow_index: torch.Tensor,
        num_flows: int,
    ) -> torch.Tensor:
        _ = packet_logits
        return self.packet_pool_head.forward_grouped(
            packet_repr.packets,
            packet_repr.packet_dir,
            packet_repr.packet_rank,
            inverse_flow_index,
            num_flows,
        )


class StageOnlyHead(nn.Module):
    """Standalone `Stage-Only` readout head (`z_stage` without PTG packet encoder)."""

    def __init__(self, stage_head: DirectionalPLEStageHead):
        super().__init__()
        self.stage_head = stage_head
        self.last_branch_logits = None

    def forward_grouped(
        self,
        packet_repr: V2PacketCarrier,
        packet_logits: torch.Tensor,
        inverse_flow_index: torch.Tensor,
        num_flows: int,
    ) -> torch.Tensor:
        _ = packet_logits
        codes = packet_repr.flow_ids.new_zeros(num_flows).scatter_reduce_(
            0, inverse_flow_index, packet_repr.flow_ids, reduce="amax", include_self=False
        )
        rows = torch.searchsorted(codes.sort().values, codes)
        assert packet_repr.summary_x is not None
        return self.stage_head(packet_repr.stage_x[rows], packet_repr.stage_mask[rows], packet_repr.summary_x[rows])


def build_ptgamoe_v2_model(
    ds_train,
    bundle: Dict[str, Any],
    *,
    fusion_mode: str = "F0",
    field_gates: bool = True,
    share_backbone: bool = False,
    scale_mode: str = "joint",
    device: torch.device,
) -> Tuple[V2PacketEncoderWrapper, nn.Module]:
    """Construct `(packet_encoder, flow_head)` for PTGAMoEv2 or any controlled ablation variant."""
    num_classes = int(bundle["num_classes"])
    moe = HierarchicalMoE(
        config_path=str(bundle["schema_path"]),
        vocab_path=str(bundle["vocab_path"]),
        num_classes=num_classes,
        expert_graph_info=ds_train.expert_graphs,
        hidden_dim=128,
        num_heads=4,
        dropout_rate=0.1,
        expert_gate_noise_std=0.01,
        fusion_mode=fusion_mode,
        field_gates=field_gates,
        share_backbone=share_backbone,
        numerical_mode="presence_norm_v2",
    )
    encoder = V2PacketEncoderWrapper(moe).to(device)

    rt_tr = bundle["rich_tables"]["train"]
    pkt_head = DirectionAwarePacketPoolHead(repr_dim=128, hidden_dim=64, num_classes=num_classes, dropout=0.15)
    stg_head = DirectionalPLEStageHead(
        stage_dim=rt_tr.stage_x.shape[-1],
        summary_dim=rt_tr.summary_x.shape[-1],
        num_classes=num_classes,
        ple_bins=8,
        hidden_dim=192,
        dropout=0.25,
    )
    stg_head.fit_train(rt_tr.stage_x, rt_tr.stage_mask, rt_tr.summary_x)

    if scale_mode == "joint":
        flow_head: nn.Module = DualBranchJointHead(pkt_head, stg_head)
    elif scale_mode == "packet_only":
        flow_head = PacketOnlyHead(pkt_head)
    elif scale_mode == "stage_only":
        flow_head = StageOnlyHead(stg_head)
    else:
        raise ValueError(f"Unsupported scale_mode: {scale_mode!r}")

    return encoder, flow_head.to(device)
