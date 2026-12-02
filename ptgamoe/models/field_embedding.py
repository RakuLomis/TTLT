"""Type- and presence-aware protocol field embedding layers."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
import yaml


class PresenceNumericalEmbedding(nn.Module):
    """Learnable multi-frequency periodic + linear numerical encoder with explicit missingness token."""

    def __init__(self, embedding_dim: int, num_frequencies: int = 4):
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.num_frequencies = int(num_frequencies)
        self.freqs = nn.Parameter(torch.linspace(0.25, 2.0, num_frequencies).unsqueeze(0))
        in_dim = 1 + 2 * num_frequencies
        self.present_proj = nn.Sequential(
            nn.Linear(in_dim, max(embedding_dim * 2, 8)),
            nn.GELU(),
            nn.Linear(max(embedding_dim * 2, 8), embedding_dim),
        )
        self.missing_token = nn.Parameter(torch.zeros(1, embedding_dim))
        nn.init.normal_(self.missing_token, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            z = x.unsqueeze(1).float()
            present = torch.ones_like(z)
        else:
            z = x[:, 0:1].float()
            present = x[:, 1:2].float()
        angles = z * self.freqs
        feat = torch.cat([z, torch.sin(angles), torch.cos(angles)], dim=-1)
        present_vec = self.present_proj(feat)
        return present * present_vec + (1.0 - present) * self.missing_token


class _AddressEmbedding(nn.Module):
    """Hierarchical Address Embedding (HAE): octet lookup + 1D-CNN + global average pooling."""

    def __init__(self, num_octets: int, embedding_dim_per_octet: int, aggregation: str = "cnn"):
        super().__init__()
        self.num_octets = int(num_octets)
        self.octet_embedders = nn.ModuleList([
            nn.Embedding(num_embeddings=256, embedding_dim=embedding_dim_per_octet)
            for _ in range(num_octets)
        ])
        self.aggregation = aggregation
        if aggregation == "cnn":
            self.agg_layer = nn.Conv1d(
                in_channels=embedding_dim_per_octet,
                out_channels=embedding_dim_per_octet,
                kernel_size=3,
                padding=1,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        octets = [self.octet_embedders[i](x[:, i]) for i in range(self.num_octets)]
        h = torch.stack(octets, dim=1)
        if self.aggregation == "cnn":
            return self.agg_layer(h.permute(0, 2, 1)).mean(dim=2)
        if self.aggregation == "concat":
            return h.view(h.size(0), -1)
        return h.sum(dim=1)


class FieldEmbedding(nn.Module):
    """Unified field-level embedder dispatching numerical, categorical, and diagnostic HAE encoders."""

    def __init__(self, config_path: str, vocab_path: str, numerical_mode: str = "presence_norm_v2"):
        super().__init__()
        if numerical_mode not in ("legacy_bn", "presence_norm_v2"):
            raise ValueError(f"Unsupported numerical_mode: {numerical_mode!r}")
        self.numerical_mode = numerical_mode
        self.config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))["field_embedding_config"]
        self.vocab_maps = yaml.safe_load(Path(vocab_path).read_text(encoding="utf-8")) or {}

        self.embedding_layers = nn.ModuleDict()
        self.embedding_slices: Dict[str, tuple[int, int]] = {}
        self.total_embedding_dim = 0

        sorted_fields = sorted(self.config.keys())
        self.field_to_key_map = {name: name.replace(".", "__") for name in sorted_fields}

        for field_name, layer_key in self.field_to_key_map.items():
            fcfg = self.config[field_name]
            ftype = fcfg["type"]
            layer = None
            out_dim = 0

            if ftype == "categorical":
                edim = int(fcfg["embedding_dim"])
                vmap = self.vocab_maps.get(field_name)
                if not vmap:
                    continue
                vocab_size = int(max(vmap.values())) + 1
                pad_idx = 0 if 0 in vmap.values() else None
                layer = nn.Embedding(vocab_size, edim, padding_idx=pad_idx)
                out_dim = edim
            elif ftype == "numerical":
                edim = int(fcfg["embedding_dim"])
                if self.numerical_mode == "presence_norm_v2":
                    layer = PresenceNumericalEmbedding(edim)
                else:
                    layer = nn.Sequential(nn.BatchNorm1d(1), nn.Linear(1, edim))
                out_dim = edim
            elif ftype == "address_ipv4":
                edim = int(fcfg["embedding_dim_per_octet"])
                layer = _AddressEmbedding(4, edim, fcfg.get("aggregation", "cnn"))
                out_dim = edim
            elif ftype == "address_mac":
                edim = int(fcfg["embedding_dim_per_octet"])
                layer = _AddressEmbedding(6, edim, fcfg.get("aggregation", "cnn"))
                out_dim = edim

            if layer is not None and out_dim > 0:
                self.embedding_layers[layer_key] = layer
                self.embedding_slices[field_name] = (self.total_embedding_dim, self.total_embedding_dim + out_dim)
                self.total_embedding_dim += out_dim

    def forward(self, batch_data_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for field_name, x in batch_data_dict.items():
            lkey = self.field_to_key_map.get(field_name)
            if lkey and lkey in self.embedding_layers:
                layer = self.embedding_layers[lkey]
                if isinstance(layer, _AddressEmbedding) and isinstance(x, list):
                    dev = next(layer.parameters()).device
                    x = torch.tensor(x, dtype=torch.long, device=dev)
                elif isinstance(layer, nn.Sequential) and isinstance(layer[0], nn.BatchNorm1d):
                    if x.dim() == 1:
                        x = x.unsqueeze(1)
                    x = x.float()
                out[field_name] = layer(x)
        return out
