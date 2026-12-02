"""Protocol Tree Graph (PTG) schema compiler, vectorized packet tensor dataset, and split loader."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Data
import yaml

from ptgamoe.data.field_encoding import (
    OOV_TOKEN,
    PORTS,
    is_metadata_field,
    is_strict_excluded,
    normalize_categorical_value,
    preprocess_address,
)
from ptgamoe.data.flow_sampler import FlowCentricBatchSampler
from ptgamoe.preprocessing.flow_features import (
    FlowRichTable,
    compute_packet_relative_numerical_columns,
    extract_flow_rich_table_from_dataframes,
)


DEFAULT_EXPERTS = ("ip", "tcp_core", "tcp_options", "tls_record", "tls_handshake")


def _find_fields_by_prefix_logically(layers: list, layer_prefixes: dict, fields: list, len_prefix: int):
    next_layers = []
    for field in fields:
        parts = field.split(".")
        prefix = ".".join(parts[:len_prefix])
        if prefix not in layers and len(parts) - len_prefix == 0:
            layer_prefixes["statistics"].append(field)
        elif field.startswith(prefix) and len(parts) - len_prefix == 1:
            layer_prefixes.setdefault(prefix, []).append(field)
            next_layers.append(field)
        elif field.startswith(prefix) and len(parts) - len_prefix >= 2:
            cur = ".".join(parts[: len_prefix + 1])
            bucket = layer_prefixes.setdefault(prefix, [])
            if cur not in bucket:
                bucket.append(cur)
                next_layers.append(cur)
    return layer_prefixes, next_layers


def protocol_tree(list_fields: List[str], list_layers: Optional[List[str]] = None) -> Dict[str, List[str]]:
    """Derive RFC hierarchical parent-child containment tree from dotted Wireshark field names."""
    if list_layers is None:
        list_layers = sorted({f.split(".")[0] for f in list_fields if f})
    tree: Dict[str, List[str]] = {item: [] for item in list_layers}
    tree["statistics"] = []
    max_depth = max((len(f.split(".")) for f in list_fields), default=1)
    cur_layers = list(list_layers)
    for depth in range(1, max_depth):
        tree, cur_layers = _find_fields_by_prefix_logically(cur_layers, tree, list_fields, depth)
    return tree


def add_root_layer(ptree: Dict[str, List[str]], mode: str = "protocol_only") -> None:
    if not ptree:
        ptree["root"] = []
        return
    parents = set(ptree.keys()) - {"root", "statistics"}
    children = {c for ch in ptree.values() for c in ch} - {"root", "statistics"}
    top = sorted(parents - children)
    if mode == "protocol_only":
        proto_nodes = [n for n in top if "." not in n]
        ptree["root"] = proto_nodes if proto_nodes else top
    else:
        ptree["root"] = top


class PTGTrafficDataset(Dataset):
    """Compiles static per-expert PTG templates (`T0`..`T6`) and caches packet field tensors in RAM."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        config_path: str,
        vocab_path: str,
        enabled_layers: Optional[List[str]] = None,
        enabled_experts: Optional[List[str]] = None,
        excluded_fields: Optional[List[str]] = None,
        physical_field_whitelist: Optional[List[str]] = None,
        use_ip_address: bool = False,
        use_mac_address: bool = False,
        use_port: bool = False,
        enable_virtual_sink: bool = True,
        virtual_sink_name: str = "__VIRTUAL_SINK__",
        graph_variant: str = "T0",
        topology_seed: int = 1001,
        numerical_mode: str = "presence_norm_v2",
        numerical_stats: Optional[Dict[str, Dict[str, float]]] = None,
        counter_mode: str = "flow_relative_v2",
        tcp_len_decoder: str = "decimal_bytes_v1",
    ):
        super().__init__()
        if graph_variant not in {f"T{i}" for i in range(7)}:
            raise ValueError(f"Unsupported graph_variant: {graph_variant!r}")
        self.graph_variant = graph_variant
        self.topology_seed = int(topology_seed)
        self.enable_virtual_sink = bool(enable_virtual_sink)
        self.virtual_sink_name = str(virtual_sink_name)
        self.use_ip_address = bool(use_ip_address)
        self.use_mac_address = bool(use_mac_address)
        self.use_port = bool(use_port)
        self.numerical_mode = numerical_mode
        self.counter_mode = counter_mode
        self.tcp_len_decoder = tcp_len_decoder
        self.numerical_stats: Dict[str, Dict[str, float]] = (
            {} if numerical_stats is None else {k: dict(v) for k, v in numerical_stats.items()}
        )
        self._fit_numerical_stats = numerical_mode == "presence_norm_v2" and numerical_stats is None
        self._presence_tensors: Dict[str, torch.Tensor] = {}
        self.informative_packet_mask: Optional[torch.Tensor] = None
        self.packet_direction: Optional[torch.Tensor] = None
        self.packet_rank: Optional[torch.Tensor] = None

        self.config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))["field_embedding_config"]
        self.vocab_maps = yaml.safe_load(Path(vocab_path).read_text(encoding="utf-8")) or {}
        self.excluded_fields = set(excluded_fields or [])
        self.yaml_defined_fields = set(self.config.keys())

        if physical_field_whitelist is not None:
            self.physical_fields = set(physical_field_whitelist) - self.excluded_fields
            self._enforce_roles = True
        else:
            self.physical_fields = (self.yaml_defined_fields & set(dataframe.columns)) - self.excluded_fields
            self._enforce_roles = False

        self.labels = torch.tensor(dataframe["label_id"].values, dtype=torch.long)
        if "stream_id" in dataframe.columns:
            flow_codes, _ = pd.factorize(dataframe["stream_id"].fillna("__MISSING__").astype(str), sort=False)
            self.flow_ids = torch.tensor(flow_codes, dtype=torch.long)
        else:
            self.flow_ids = torch.arange(len(dataframe), dtype=torch.long)

        self.port_fields = set(PORTS)
        port_bin_vocab = {0: 0, 1: 1, 2: 2, 3: 3}
        for pf in self.port_fields:
            self.vocab_maps[pf] = port_bin_vocab

        eligible = set(self.physical_fields)
        ip_f = eligible & {f for f in eligible if f.startswith("ip.")}
        tcp_core_f = {f for f in eligible if f.startswith("tcp.") and "options" not in f}
        if not self.use_ip_address:
            ip_f -= {"ip.src", "ip.dst"}
        if not self.use_port:
            tcp_core_f -= self.port_fields

        expert_defs = {
            "ip": ip_f,
            "tcp_core": tcp_core_f,
            "tcp_options": {f for f in eligible if f.startswith("tcp.options.")},
            "tls_record": {f for f in eligible if f.startswith("tls.record.")},
            "tls_handshake": {f for f in eligible if f.startswith("tls.handshake.")},
        }
        if enabled_layers is not None:
            lmap = {"ip": ["ip"], "tcp": ["tcp_core", "tcp_options"], "tls": ["tls_record", "tls_handshake"]}
            allowed = {e for ly in enabled_layers for e in lmap.get(ly, [])}
            expert_defs = {k: v for k, v in expert_defs.items() if k in allowed}
        if enabled_experts is not None:
            req = set(enabled_experts)
            expert_defs = {k: v for k, v in expert_defs.items() if k in req}

        self.expert_graphs: Dict[str, Dict[str, Any]] = {}
        self.all_feature_cols: set[str] = set()
        for name, efields in expert_defs.items():
            real_nodes = sorted(efields & self.physical_fields)
            if not real_nodes:
                continue
            ptree = protocol_tree(real_nodes, list_layers=None)
            add_root_layer(ptree, mode="protocol_only")
            self.expert_graphs[name] = self._build_variant_graph(name, ptree, real_nodes)
            self.all_feature_cols.update(real_nodes)

        processed_df = self._preprocess_columns(dataframe)
        self._preload_tensors(processed_df)

    def _create_edge_index(self, ptree: Dict[str, List[str]], idx_map: Dict[str, int]) -> torch.Tensor:
        edges = []
        for parent, children in ptree.items():
            if parent in idx_map:
                pi = idx_map[parent]
                for child in children:
                    if child in idx_map:
                        ci = idx_map[child]
                        edges.append([ci, pi])
                        edges.append([pi, ci])
        if not edges:
            return torch.empty((2, 0), dtype=torch.long)
        return torch.tensor(edges, dtype=torch.long).t().contiguous()

    def _build_variant_graph(self, expert_name: str, ptree: Dict[str, List[str]], real_nodes: List[str]) -> Dict[str, Any]:
        nodes = set(ptree) - {"statistics"}
        nodes.update(c for ch in ptree.values() for c in ch)
        nodes.discard("statistics")
        hierarchy = {p: [c for c in ch if c in nodes] for p, ch in ptree.items() if p in nodes}
        orig_pairs = {(p, c) for p, ch in hierarchy.items() for c in ch}
        physical = set(real_nodes)
        variant = self.graph_variant

        if variant == "T2":
            movable = sorted(nodes - {"root", self.virtual_sink_name})
            exp_seed = int.from_bytes(hashlib.sha256(f"{self.topology_seed}:{expert_name}".encode()).digest()[:8], "big")
            shuffled = movable.copy()
            random.Random(exp_seed).shuffle(shuffled)
            mapping = dict(zip(movable, shuffled))
            transformed = {(mapping.get(p, p), mapping.get(c, c)) for p, c in orig_pairs}
            if transformed == orig_pairs and len(movable) > 1:
                for off in range(1, len(movable)):
                    mapping = dict(zip(movable, movable[off:] + movable[:off]))
                    transformed = {(mapping.get(p, p), mapping.get(c, c)) for p, c in orig_pairs}
                    if transformed != orig_pairs:
                        break
            hierarchy = {n: [] for n in sorted(nodes)}
            for p, c in sorted(transformed):
                hierarchy[p].append(c)

        if variant == "T6":
            parents = {c: p for p, c in orig_pairs}
            kept = set(real_nodes)
            hierarchy = {n: [] for n in sorted(kept)}
            for child in sorted(kept):
                p = parents.get(child)
                seen = set()
                while p is not None and p not in kept:
                    if p in seen:
                        raise ValueError("Cycle detected in PTG hierarchy")
                    seen.add(p)
                    p = parents.get(p)
                if p is not None:
                    hierarchy[p].append(child)
            nodes = kept

        sink_present = self.enable_virtual_sink and variant != "T3"
        if sink_present:
            nodes.add(self.virtual_sink_name)
        all_nodes = sorted(nodes)
        idx_map = {n: i for i, n in enumerate(all_nodes)}
        h_edges = self._create_edge_index(hierarchy, idx_map)
        if variant in {"T1", "T4"}:
            h_edges = torch.empty((2, 0), dtype=torch.long)
        edge_index = h_edges
        if sink_present and variant != "T1":
            s_idx = idx_map[self.virtual_sink_name]
            s_edges = []
            for n in all_nodes:
                if n != self.virtual_sink_name:
                    ni = idx_map[n]
                    s_edges.append([s_idx, ni])
                    s_edges.append([ni, s_idx])
            if s_edges:
                s_tensor = torch.tensor(s_edges, dtype=torch.long).t().contiguous()
                edge_index = s_tensor if edge_index.numel() == 0 else torch.cat([edge_index, s_tensor], dim=1).contiguous()

        node_roles = {
            n: (
                "sink" if n == self.virtual_sink_name
                else "root" if n == "root"
                else "physical" if n in physical
                else "abstract"
            )
            for n in all_nodes
        }
        readout = (
            [i for i, n in enumerate(all_nodes) if n != self.virtual_sink_name]
            if variant == "T5"
            else list(range(len(all_nodes)))
        )
        named_edges = sorted((all_nodes[a], all_nodes[b]) for a, b in edge_index.t().tolist())
        return {
            "real_nodes": list(real_nodes),
            "all_nodes": all_nodes,
            "field_to_node_idx": idx_map,
            "edge_index": edge_index,
            "readout_node_indices": readout,
            "graph_variant": variant,
            "node_roles": node_roles,
            "enforce_node_roles": self._enforce_roles,
            "hierarchy_directed_edges": int(h_edges.shape[1]),
            "topology_hash": hashlib.sha256(json.dumps({"nodes": all_nodes, "edges": named_edges}, sort_keys=True).encode()).hexdigest(),
        }

    def _preprocess_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        max_long = torch.iinfo(torch.long).max

        def _bin_port(x):
            if not pd.notna(x):
                return 0
            try:
                p = int(str(x).split(".")[0], 16)
                return 1 if 1 <= p <= 1023 else 2 if 1024 <= p <= 49151 else 3 if p >= 49152 else 0
            except ValueError:
                return 0

        def _hex_int(x):
            if not pd.notna(x):
                return 0
            try:
                return min(int(str(x).split(".")[0], 16), max_long)
            except ValueError:
                return 0

        counter_overrides = {}
        if self.counter_mode == "flow_relative_v2":
            counter_overrides, info_mask, dir_sign = compute_packet_relative_numerical_columns(df, flow_col="stream_id")
            self.informative_packet_mask = torch.from_numpy(info_mask)
            self.packet_direction = torch.from_numpy(dir_sign)
            ranks = df.groupby("stream_id", sort=False).cumcount().to_numpy(dtype=np.int64)
            self.packet_rank = torch.from_numpy(ranks)

        out_cols: Dict[str, Any] = {}
        for fname in sorted(self.all_feature_cols & set(df.columns)):
            if fname not in self.config:
                continue
            fcfg = self.config[fname]
            ftype = fcfg["type"]
            col = df[fname]

            if ftype in ("address_ipv4", "address_mac"):
                out_cols[fname] = col.apply(lambda v: preprocess_address(v, ftype))
            elif ftype == "categorical":
                if fname in self.port_fields and self.use_port:
                    vmap = self.vocab_maps[fname]
                    out_cols[fname] = col.apply(_bin_port).map(vmap).fillna(0).astype(np.int32)
                elif fname in self.vocab_maps:
                    vmap = self.vocab_maps[fname]
                    oov = vmap.get(OOV_TOKEN, 0)
                    out_cols[fname] = col.map(normalize_categorical_value).map(vmap).fillna(oov).astype(np.int32)
            elif ftype == "numerical":
                if fname in counter_overrides:
                    raw_vals, present_mask = counter_overrides[fname]
                    raw_vals = raw_vals.astype(np.float32)
                else:
                    present_mask = col.astype(str).str.strip().ne("").to_numpy(dtype=bool)
                    if fname == "tcp.len" and self.tcp_len_decoder == "decimal_bytes_v1":
                        raw_vals = pd.to_numeric(col, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
                    else:
                        raw_vals = col.apply(_hex_int).to_numpy(dtype=np.float32)

                log_vals = np.log1p(np.clip(raw_vals, a_min=0.0, a_max=None)).astype(np.float32)
                if self.numerical_mode == "presence_norm_v2":
                    if self._fit_numerical_stats:
                        if present_mask.any():
                            obs = log_vals[present_mask].astype(np.float64)
                            mean_f, std_f = float(obs.mean()), float(max(obs.std(), 0.01))
                        else:
                            mean_f, std_f = 0.0, 1.0
                        self.numerical_stats[fname] = {"mean": mean_f, "std": std_f}
                    else:
                        st = self.numerical_stats[fname]
                        mean_f, std_f = float(st["mean"]), float(max(st["std"], 0.01))
                    z_vals = np.where(present_mask, np.clip((log_vals - mean_f) / std_f, -10.0, 10.0), 0.0).astype(np.float32)
                    self._presence_tensors[fname] = torch.from_numpy(np.stack([z_vals, present_mask.astype(np.float32)], axis=1))
                    out_cols[fname] = z_vals
                else:
                    out_cols[fname] = log_vals
        return pd.DataFrame(out_cols)

    def _preload_tensors(self, processed_df: pd.DataFrame) -> None:
        self.tensor_cache: Dict[str, Dict[str, torch.Tensor]] = {}
        n = len(self.labels)
        for exp_name, ginfo in self.expert_graphs.items():
            self.tensor_cache[exp_name] = {}
            real_set = set(ginfo["real_nodes"])
            for fname in ginfo["all_nodes"]:
                ftype = self.config.get(fname, {}).get("type", "categorical")
                if fname in real_set and fname in processed_df.columns:
                    col = processed_df[fname]
                    if ftype in ("address_ipv4", "address_mac"):
                        t = torch.tensor(col.tolist(), dtype=torch.long)
                    elif ftype == "numerical":
                        t = self._presence_tensors[fname] if self.numerical_mode == "presence_norm_v2" else torch.from_numpy(col.fillna(0).values.astype(np.float32))
                    else:
                        t = torch.from_numpy(col.fillna(0).values.astype(np.int64))
                else:
                    if ftype == "address_ipv4":
                        t = torch.zeros((n, 4), dtype=torch.long)
                    elif ftype == "address_mac":
                        t = torch.zeros((n, 6), dtype=torch.long)
                    elif ftype == "numerical":
                        t = torch.zeros((n, 2), dtype=torch.float32) if self.numerical_mode == "presence_norm_v2" else torch.zeros((n,), dtype=torch.float32)
                    else:
                        t = torch.zeros((n,), dtype=torch.long)
                self.tensor_cache[exp_name][fname] = t

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> int:
        return int(idx)

    @staticmethod
    def _batch_edge_index(base_edge_index: torch.Tensor, num_nodes: int, batch_size: int) -> torch.Tensor:
        if base_edge_index.numel() == 0:
            return torch.empty((2, 0), dtype=torch.long)
        offsets = torch.arange(batch_size, dtype=base_edge_index.dtype).view(batch_size, 1, 1) * num_nodes
        return (base_edge_index.unsqueeze(0) + offsets).permute(1, 0, 2).reshape(2, -1).contiguous()

    def collate_from_index(self, batch_indices: List[int]) -> Dict[str, Any]:
        if not batch_indices:
            return {}
        idx = torch.as_tensor(batch_indices, dtype=torch.long)
        bsz = idx.numel()
        labels = self.labels.index_select(0, idx)
        flow_ids = self.flow_ids.index_select(0, idx)
        batched: Dict[str, Any] = {}

        for exp_name, ginfo in self.expert_graphs.items():
            ecache = self.tensor_cache[exp_name]
            fdict = {fn: ecache[fn].index_select(0, idx) for fn in ginfo["all_nodes"]}
            n_nodes = len(ginfo["all_nodes"])
            batched[exp_name] = Data(
                edge_index=self._batch_edge_index(ginfo["edge_index"], n_nodes, bsz),
                batch=torch.arange(bsz, dtype=torch.long).repeat_interleave(n_nodes),
                y=labels,
                num_nodes=bsz * n_nodes,
                **fdict,
            )

        batched["flow_ids"] = flow_ids
        if self.informative_packet_mask is not None:
            batched["informative_mask"] = self.informative_packet_mask.index_select(0, idx)
        if self.packet_direction is not None:
            batched["packet_dir"] = self.packet_direction.index_select(0, idx)
        if self.packet_rank is not None:
            batched["packet_rank"] = self.packet_rank.index_select(0, idx)
        return batched


GNNTrafficDataset = PTGTrafficDataset


def attach_flow_tables_to_dataset(
    dataset: PTGTrafficDataset,
    frame: pd.DataFrame,
    flow_ids_ordered: tuple[str, ...],
    packet_ids_by_flow: tuple[tuple[str, ...], ...],
    labels_by_flow: np.ndarray,
    stage_x: torch.Tensor,
    stage_mask: torch.Tensor,
    summary_x: Optional[torch.Tensor] = None,
) -> None:
    """Attach flow-level 9-stage and 387-D summary tensors to packet dataset's collate fn."""
    grouped: Dict[str, List[str]] = {}
    labels_df: Dict[str, int] = {}
    for fid, pid, lbl in zip(frame["stream_id"].astype(str), frame["source_packet_id"].astype(str), frame["label_id"].astype(int)):
        grouped.setdefault(fid, []).append(pid)
        labels_df[fid] = lbl

    if tuple(sorted(grouped)) != flow_ids_ordered:
        raise ValueError("Flow ID set mismatch between packet frame and flow stage table")
    for fi, fid in enumerate(flow_ids_ordered):
        if tuple(grouped[fid]) != tuple(packet_ids_by_flow[fi]) or labels_df[fid] != int(labels_by_flow[fi]):
            raise ValueError(f"Packet sequence or label mismatch on flow {fid}")

    pos_map = {fid: i for i, fid in enumerate(flow_ids_ordered)}
    dataset.flow_ids = torch.tensor([pos_map[f] for f in frame["stream_id"].astype(str)], dtype=torch.long)

    base_collate = dataset.collate_from_index

    def collate_with_flow_tables(indices: List[int]) -> Dict[str, Any]:
        batch = base_collate(indices)
        if not batch:
            return batch
        uf = batch["flow_ids"].unique(sorted=True)
        batch["stage_x"] = stage_x.index_select(0, uf)
        batch["stage_mask"] = stage_mask.index_select(0, uf)
        if summary_x is not None:
            batch["summary_x"] = summary_x.index_select(0, uf)
        return batch

    dataset.collate_from_index = collate_with_flow_tables  # type: ignore[method-assign]


def _build_model_frame(raw: pd.DataFrame, index: pd.DataFrame, schema: Dict[str, Any], is_retained: bool) -> pd.DataFrame:
    if not is_retained:
        bad = sorted(f for f in schema if is_strict_excluded(f) or is_metadata_field(f))
        if bad:
            raise ValueError(f"Strict SII-excluded fields leaked into schema: {bad}")
    out = pd.DataFrame({
        "stream_id": index["flow_id"].astype(str),
        "source_packet_id": index["packet_id"].astype(str),
        "label_id": index["label_id"].astype(int),
    })
    for fn in schema:
        out[fn] = raw[fn].astype(str) if fn in raw.columns else ""
    return out


def load_table_bundle(
    data_dir: Path,
    *,
    condition: str = "drop",
    prefix_k: int = 64,
    schema_yaml_path: Path,
    label_map_path: Optional[Path] = None,
    meta_out_dir: Path,
) -> Dict[str, Any]:
    """Load `{train,validation,test}.{fields,index}.csv.gz`, fit TRAIN schema/vocab, and extract flow stage tables."""
    if condition not in ("drop", "retained"):
        raise ValueError(f"condition must be 'drop' or 'retained', got {condition!r}")
    data_dir = Path(data_dir).resolve()
    cond_dir = data_dir / condition if (data_dir / condition).is_dir() else data_dir
    source_yaml = yaml.safe_load(Path(schema_yaml_path).read_text(encoding="utf-8"))["field_embedding_config"]

    raw_by_split: Dict[str, pd.DataFrame] = {}
    idx_by_split: Dict[str, pd.DataFrame] = {}
    for split in ("train", "validation", "test"):
        fp = cond_dir / f"{split}.fields.csv.gz"
        ip = cond_dir / f"{split}.index.csv.gz"
        if not (fp.is_file() and ip.is_file()):
            raise FileNotFoundError(f"Missing {split} table pair in {cond_dir}")
        rdf = pd.read_csv(fp, dtype=str, keep_default_na=False)
        idf = pd.read_csv(ip, dtype=str, keep_default_na=False)
        if prefix_k < 64:
            keep = idf["packet_rank"].astype(int) < int(prefix_k)
            rdf = rdf.loc[keep].reset_index(drop=True)
            idf = idf.loc[keep].reset_index(drop=True)
        raw_by_split[split] = rdf
        idx_by_split[split] = idf

    is_retained = condition == "retained"
    raw_tr_full = (
        pd.read_csv(cond_dir / "train.fields.csv.gz", dtype=str, keep_default_na=False)
        if prefix_k < 64
        else raw_by_split["train"]
    )
    cand_fields = [
        f
        for f in raw_tr_full.columns
        if f in source_yaml
        and f.startswith(("ip.", "tcp.", "tls.record.", "tls.handshake."))
        and not is_metadata_field(f)
        and (is_retained or not is_strict_excluded(f))
    ]
    observed = {f for f in cand_fields if raw_tr_full[f].str.strip().ne("").any()}
    schema = {f: source_yaml[f] for f in cand_fields if f in observed}

    vocab: Dict[str, Any] = {}
    raw_tr = raw_by_split["train"]
    for fn, fspec in schema.items():
        if is_retained and fn in PORTS:
            vocab[fn] = {0: 0, 1: 1, 2: 2, 3: 3}
        elif fspec["type"] == "categorical":
            vals = sorted(set(raw_tr[fn].map(normalize_categorical_value)) - {OOV_TOKEN})
            vocab[fn] = {OOV_TOKEN: 0, **{v: i for i, v in enumerate(vals, 1)}}

    meta_out_dir = Path(meta_out_dir)
    meta_out_dir.mkdir(parents=True, exist_ok=True)
    schema_path = meta_out_dir / "schema.yaml"
    vocab_path = meta_out_dir / "vocab.yaml"
    schema_path.write_text(yaml.safe_dump({"field_embedding_config": schema}, sort_keys=False), encoding="utf-8")
    vocab_path.write_text(yaml.safe_dump(vocab, sort_keys=False), encoding="utf-8")

    frames: Dict[str, pd.DataFrame] = {}
    rich_tables: Dict[str, FlowRichTable] = {}
    for split in ("train", "validation", "test"):
        frames[split] = _build_model_frame(raw_by_split[split], idx_by_split[split], schema, is_retained=is_retained)
        idx_typed = idx_by_split[split].assign(
            label_id=idx_by_split[split]["label_id"].astype(int),
            packet_rank=idx_by_split[split]["packet_rank"].astype(int),
        )
        rich_tables[split] = extract_flow_rich_table_from_dataframes(raw_by_split[split], idx_typed, split=split)

    lm_candidate = label_map_path or (data_dir / "label_map.json")
    if Path(lm_candidate).is_file():
        lm_raw = json.loads(Path(lm_candidate).read_text(encoding="utf-8"))
        id_to_lbl = {int(v): k for k, v in lm_raw.get("label_to_id", lm_raw).items()}
        num_classes = len(id_to_lbl)
        class_names = [id_to_lbl[i] for i in range(num_classes)]
    else:
        num_classes = int(max(idx_by_split["train"]["label_id"].astype(int).max(), 0)) + 1
        class_names = [f"class_{i}" for i in range(num_classes)]

    return {
        "condition": condition,
        "prefix_k": int(prefix_k),
        "num_classes": num_classes,
        "class_names": class_names,
        "frames": frames,
        "raw_by_split": raw_by_split,
        "schema": schema,
        "vocab": vocab,
        "schema_path": schema_path,
        "vocab_path": vocab_path,
        "rich_tables": rich_tables,
    }


def instantiate_datasets_from_bundle(
    bundle: Dict[str, Any],
    *,
    graph_variant: str = "T0",
    topology_seed: int = 1001,
) -> Dict[str, PTGTrafficDataset]:
    """Instantiate TRAIN/VAL/TEST `PTGTrafficDataset` splits sharing TRAIN-fitted numerical stats."""
    is_retained = bundle["condition"] == "retained"
    schema = bundle["schema"]
    datasets: Dict[str, PTGTrafficDataset] = {}
    frozen_stats: Optional[Dict[str, Dict[str, float]]] = None

    for split in ("train", "validation", "test"):
        frame = bundle["frames"][split]
        excluded = (
            ["stream_id", "source_packet_id", "label_id"]
            if is_retained
            else [f for f in frame.columns if is_strict_excluded(f) or is_metadata_field(f)]
        )
        ds = PTGTrafficDataset(
            frame,
            str(bundle["schema_path"]),
            str(bundle["vocab_path"]),
            enabled_layers=["ip", "tcp", "tls"],
            enabled_experts=list(DEFAULT_EXPERTS),
            excluded_fields=excluded,
            physical_field_whitelist=list(schema.keys()),
            use_ip_address=is_retained,
            use_mac_address=False,
            use_port=is_retained,
            enable_virtual_sink=True,
            graph_variant=graph_variant,
            topology_seed=topology_seed,
            numerical_mode="presence_norm_v2",
            numerical_stats=frozen_stats,
            counter_mode="flow_relative_v2",
            tcp_len_decoder="decimal_bytes_v1",
        )
        if split == "train":
            frozen_stats = dict(ds.numerical_stats)

        rt: FlowRichTable = bundle["rich_tables"][split]
        attach_flow_tables_to_dataset(
            ds,
            frame,
            rt.flow_ids,
            rt.packet_ids,
            rt.labels,
            torch.from_numpy(rt.stage_x),
            torch.from_numpy(rt.stage_mask),
            torch.from_numpy(rt.summary_x),
        )
        datasets[split] = ds
    return datasets


def make_dataloaders(
    datasets: Mapping[str, PTGTrafficDataset],
    *,
    prefix_k: int = 64,
    flows_per_batch: int = 32,
    seed: int = 42,
) -> Dict[str, DataLoader]:
    tr, va, te = datasets["train"], datasets["validation"], datasets["test"]
    return {
        "train": DataLoader(
            tr,
            batch_sampler=FlowCentricBatchSampler(tr.flow_ids, prefix_k, flows_per_batch, shuffle_flows=True, seed=seed),
            num_workers=0,
            collate_fn=tr.collate_from_index,
        ),
        "validation": DataLoader(
            va,
            batch_sampler=FlowCentricBatchSampler(va.flow_ids, prefix_k, flows_per_batch, shuffle_flows=False),
            num_workers=0,
            collate_fn=va.collate_from_index,
        ),
        "test": DataLoader(
            te,
            batch_sampler=FlowCentricBatchSampler(te.flow_ids, prefix_k, flows_per_batch, shuffle_flows=False),
            num_workers=0,
            collate_fn=te.collate_from_index,
        ),
    }
