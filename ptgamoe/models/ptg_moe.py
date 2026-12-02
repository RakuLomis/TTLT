"""Protocol-subtree GAT expert (`PTGAMiniExpert`) and cooperative soft-gated `HierarchicalMoE`."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool

from ptgamoe.models.field_embedding import FieldEmbedding


class PTGAMiniExpert(nn.Module):
    """Single protocol-subtree expert: Feature Alignment + LayerNorm + Sigmoid Gate + 2-Layer GAT + Readout."""

    def __init__(
        self,
        field_embedder: FieldEmbedding,
        node_fields_list: List[str],
        edge_index: torch.Tensor,
        hidden_dim: int = 128,
        num_heads: int = 4,
        dropout_rate: float = 0.1,
        readout_node_indices: Optional[List[int]] = None,
        field_gates: bool = True,
        node_roles: Optional[Dict[str, str]] = None,
    ):
        super().__init__()
        self.field_embedder = field_embedder
        self.node_fields = list(node_fields_list)
        self.num_nodes = len(self.node_fields)
        self.hidden_dim = int(hidden_dim)
        self.dropout_rate = float(dropout_rate)
        self.field_gates = bool(field_gates)
        self.node_roles = dict(node_roles) if node_roles is not None else None
        self.readout_node_indices = (
            list(range(self.num_nodes)) if readout_node_indices is None else list(readout_node_indices)
        )
        self.register_buffer("base_edge_index", edge_index)

        self.abstract_node_embeddings = nn.Embedding(num_embeddings=self.num_nodes, embedding_dim=self.hidden_dim)
        nn.init.normal_(self.abstract_node_embeddings.weight, mean=0.0, std=0.01)

        self.aligners = nn.ModuleDict()
        unique_dims = set()
        for fname in self.node_fields:
            if fname in self.field_embedder.embedding_slices:
                s, e = self.field_embedder.embedding_slices[fname]
                if e > s:
                    unique_dims.add(e - s)
        for dim in sorted(unique_dims):
            self.aligners[f"aligner_from_{dim}"] = nn.Linear(dim, self.hidden_dim)

        self.conv1 = GATConv(self.hidden_dim, self.hidden_dim, heads=num_heads, dropout=self.dropout_rate)
        self.conv2 = GATConv(self.hidden_dim * num_heads, self.hidden_dim, heads=1, concat=False, dropout=self.dropout_rate)

        initial_logits = torch.full((self.num_nodes,), 2.2)
        self.feature_mask_logits = nn.Parameter(initial_logits, requires_grad=self.field_gates)
        self.align_norm = nn.LayerNorm(self.hidden_dim)

    def _align_fused(self, embedded_vectors: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        aligned: Dict[str, torch.Tensor] = {}
        vecs_by_dim = defaultdict(list)
        names_by_dim = defaultdict(list)
        for name, vec in embedded_vectors.items():
            dim = vec.shape[-1]
            if f"aligner_from_{dim}" in self.aligners:
                vecs_by_dim[dim].append(vec)
                names_by_dim[dim].append(name)
        for dim, vecs in vecs_by_dim.items():
            stacked = torch.stack(vecs, dim=1)
            proj = self.aligners[f"aligner_from_{dim}"](stacked)
            for i, name in enumerate(names_by_dim[dim]):
                aligned[name] = proj[:, i, :]
        return aligned

    def forward(self, data):
        batch_dict = {
            k: v for k, v in data if k not in ("edge_index", "y", "num_nodes", "batch", "ptr")
        }
        if self.node_roles is not None:
            batch_dict = {k: v for k, v in batch_dict.items() if self.node_roles.get(k) == "physical"}

        embedded = self.field_embedder(batch_dict)
        aligned = self._align_fused(embedded)

        if hasattr(data, "num_graphs"):
            B = data.num_graphs
        elif hasattr(data, "y") and data.y is not None:
            B = int(data.y.size(0))
        else:
            B = int(data.batch.max().item()) + 1

        device = next(self.parameters()).device
        node_features = []
        for node_idx, fname in enumerate(self.node_fields):
            vec = aligned.get(fname)
            if self.node_roles is not None and self.node_roles[fname] == "physical" and vec is None:
                raise ValueError(f"Physical node {fname!r} has no configured field embedding")
            if vec is not None:
                node_features.append(vec)
            else:
                tok = self.abstract_node_embeddings(torch.tensor(node_idx, device=device)).unsqueeze(0).expand(B, -1)
                node_features.append(tok)

        stacked_x = self.align_norm(torch.stack(node_features, dim=1))
        feature_gate = (
            torch.sigmoid(self.feature_mask_logits) if self.field_gates else torch.ones_like(self.feature_mask_logits)
        )
        stacked_x = stacked_x * feature_gate.view(1, -1, 1)

        x = stacked_x.view(-1, self.hidden_dim)
        edge_index = data.edge_index.to(device)
        batch_idx = data.batch.to(device)

        x = F.dropout(x, p=self.dropout_rate, training=self.training)
        x = F.elu(self.conv1(x, edge_index))
        x = self.conv2(x, edge_index)

        if len(self.readout_node_indices) == self.num_nodes:
            graph_emb = global_mean_pool(x, batch_idx)
        else:
            sel = torch.tensor(self.readout_node_indices, device=device)
            graph_emb = x.view(B, self.num_nodes, self.hidden_dim).index_select(1, sel).mean(dim=1)
        return graph_emb, feature_gate


class HierarchicalMoE(nn.Module):
    """Protocol-aligned expert committee with cooperative soft-gated MoE routing (`F0/F1/F2`, `S1`, `G1`)."""

    def __init__(
        self,
        config_path: str,
        vocab_path: str,
        num_classes: int,
        expert_graph_info: Dict[str, Dict[str, Any]],
        hidden_dim: int = 128,
        num_heads: int = 4,
        dropout_rate: float = 0.1,
        expert_gate_noise_std: float = 0.01,
        fusion_mode: str = "F0",
        field_gates: bool = True,
        share_backbone: bool = False,
        numerical_mode: str = "presence_norm_v2",
    ):
        super().__init__()
        if fusion_mode not in {"F0", "F1", "F2"}:
            raise ValueError(f"fusion_mode must be F0, F1, or F2, got {fusion_mode!r}")
        self.hidden_dim = int(hidden_dim)
        self.expert_gate_noise_std = float(expert_gate_noise_std)
        self.fusion_mode = fusion_mode
        self.field_gates = bool(field_gates)
        self.share_backbone = bool(share_backbone)

        self.shared_field_embedder = FieldEmbedding(config_path, vocab_path, numerical_mode=numerical_mode)
        self.experts = nn.ModuleDict()
        for name, ginfo in expert_graph_info.items():
            self.experts[name] = PTGAMiniExpert(
                field_embedder=self.shared_field_embedder,
                node_fields_list=ginfo["all_nodes"],
                edge_index=ginfo["edge_index"],
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                dropout_rate=dropout_rate,
                readout_node_indices=ginfo.get("readout_node_indices"),
                field_gates=self.field_gates,
                node_roles=ginfo.get("node_roles") if ginfo.get("enforce_node_roles", False) else None,
            )

        if self.share_backbone and self.experts:
            shared_aligners = {}
            first_exp = next(iter(self.experts.values()))
            for exp in self.experts.values():
                exp.conv1 = first_exp.conv1
                exp.conv2 = first_exp.conv2
                exp.align_norm = first_exp.align_norm
                for k, al in list(exp.aligners.items()):
                    shared_aligners.setdefault(k, al)
                    exp.aligners[k] = shared_aligners[k]

        self.gnn_expert_names = sorted(self.experts.keys())
        self.num_gnn_experts = len(self.gnn_expert_names)
        self.num_total_experts = self.num_gnn_experts
        total_concat_dim = self.hidden_dim * self.num_total_experts

        if self.fusion_mode == "F0":
            self.gating_network = nn.Sequential(
                nn.Linear(total_concat_dim, self.hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(self.hidden_dim // 2, self.num_total_experts),
            )
        elif self.fusion_mode == "F2":
            self.concat_projector = nn.Sequential(nn.Linear(total_concat_dim, self.hidden_dim), nn.ReLU())

        self._latest_expert_weights: Optional[torch.Tensor] = None
        self.aggregator = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim * 2),
            nn.LeakyReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(self.hidden_dim * 2, num_classes),
        )

    def forward(self, batch_dict: Mapping[str, Any], return_packet_repr: bool = False):
        expert_embeddings = []
        all_gates: Dict[str, torch.Tensor] = {}
        for name in self.gnn_expert_names:
            emb, gate = self.experts[name](batch_dict[name])
            expert_embeddings.append(emb)
            if self.field_gates:
                all_gates[name] = gate

        z_concat = torch.cat(expert_embeddings, dim=1)
        if self.fusion_mode == "F2":
            self._latest_expert_weights = None
            fused = self.concat_projector(z_concat)
        else:
            if self.fusion_mode == "F1":
                weights = z_concat.new_full((z_concat.size(0), self.num_total_experts), 1.0 / self.num_total_experts)
            else:
                weights = torch.sigmoid(self.gating_network(z_concat))
                if self.training and self.expert_gate_noise_std > 0.0:
                    weights = torch.clamp(weights + torch.randn_like(weights) * self.expert_gate_noise_std, 0.0, 1.0)
            self._latest_expert_weights = weights.detach()
            stacked = torch.stack(expert_embeddings, dim=1)
            fused = torch.sum(stacked * weights.unsqueeze(-1), dim=1)

        logits = self.aggregator(fused)
        if return_packet_repr:
            return logits, all_gates, fused
        return logits, all_gates


@dataclass
class V2PacketCarrier:
    packets: torch.Tensor
    flow_ids: torch.Tensor
    packet_dir: torch.Tensor
    packet_rank: torch.Tensor
    stage_x: torch.Tensor
    stage_mask: torch.Tensor
    summary_x: Optional[torch.Tensor] = None

    def size(self, dim: int) -> int:
        return self.packets.size(dim)


class V2PacketEncoderWrapper(nn.Module):
    """Packages packet representations alongside per-packet flow/direction/stage context."""

    def __init__(self, encoder: HierarchicalMoE):
        super().__init__()
        self.encoder = encoder

    def forward(self, batch: Mapping[str, Any], return_packet_repr: bool = False):
        if not return_packet_repr:
            return self.encoder(batch)
        logits, gates, pkt_repr = self.encoder(batch, return_packet_repr=True)
        carrier = V2PacketCarrier(
            packets=pkt_repr,
            flow_ids=batch["flow_ids"],
            packet_dir=batch["packet_dir"],
            packet_rank=batch["packet_rank"],
            stage_x=batch["stage_x"],
            stage_mask=batch["stage_mask"],
            summary_x=batch.get("summary_x"),
        )
        return logits, gates, carrier
