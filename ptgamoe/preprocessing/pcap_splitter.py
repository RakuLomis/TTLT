"""Session-disjoint PCAP flow assembly and compressed field/index table builder."""
from __future__ import annotations

from collections import defaultdict
import csv
from decimal import Decimal
import gzip
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Dict, List, Tuple

import dpkt

from ptgamoe.preprocessing.pdml_extractor import (
    dissect_flow_batch_pdml,
    extract_ip_packet,
    load_retained_field_list,
    load_sii_drop_policy,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_bidirectional_flows_from_pcap(
    pcap_path: Path,
    *,
    capture_id: str,
    label_id: int,
    max_packets_per_flow: int = 64,
    min_tcp_packets: int = 3,
) -> List[Tuple[Dict[str, Any], List[Dict[str, Any]], List[bytes], frozenset]]:
    """Assemble bidirectional IPv4/TCP flows from a single PCAP/PCAPNG file up to K packets."""
    streams: Dict[frozenset, List[Tuple[int, Decimal, bytes]]] = defaultdict(list)
    with Path(pcap_path).open("rb") as fh:
        magic = fh.read(4)
        fh.seek(0)
        is_ng = magic == bytes.fromhex("0a0d0d0a")
        reader = dpkt.pcapng.Reader(fh) if is_ng else dpkt.pcap.Reader(fh)
        linktype = reader.datalink()
        for frame_no, (ts, raw_frame) in enumerate(reader, start=1):
            try:
                raw_ip, _, _, endpoints, _ = extract_ip_packet(raw_frame, linktype)
            except ValueError:
                continue
            ep_a = (endpoints[0], endpoints[1])
            ep_b = (endpoints[2], endpoints[3])
            bi_key = frozenset((ep_a, ep_b))
            if len(streams[bi_key]) < max_packets_per_flow:
                streams[bi_key].append((frame_no, Decimal(str(ts)), raw_ip))

    flows_out = []
    for s_idx, (bi_key, pkts) in enumerate(streams.items()):
        if len(pkts) < min_tcp_packets:
            continue
        flow_id = f"{capture_id}:tcp:{s_idx}"
        flow_meta = {"flow_id": flow_id, "label_id": int(label_id)}
        pkts_meta = []
        raw_ips = []
        for rank, (fno, ts_dec, rip) in enumerate(pkts):
            pid = f"{flow_id}:pkt:{rank}"
            pkts_meta.append({
                "packet_id": pid,
                "source_packet_id": pid,
                "packet_rank": rank,
                "original_frame_number": fno,
                "frame.time_epoch": f"{ts_dec:.6f}",
                "source_ip_sha256": hashlib.sha256(rip).hexdigest(),
            })
            raw_ips.append(rip)
        flows_out.append((flow_meta, pkts_meta, raw_ips, bi_key))
    return flows_out


def stratified_session_split(
    captures: List[Dict[str, Any]],
    *,
    seed: int = 42,
    ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
) -> Dict[str, str]:
    """Assign parent captures to ('train', 'validation', 'test') with zero session overlap."""
    by_label: Dict[str, List[str]] = defaultdict(list)
    for c in captures:
        by_label[c["label"]].append(c["capture_id"])
    rng = random.Random(seed)
    split_map: Dict[str, str] = {}
    for _, cap_ids in sorted(by_label.items()):
        ids = sorted(cap_ids)
        rng.shuffle(ids)
        n = len(ids)
        n_val = max(1, round(n * ratios[1])) if n >= 3 else 0
        n_te = max(1, round(n * ratios[2])) if n >= 3 else 0
        n_tr = max(1, n - n_val - n_te)
        for cid in ids[:n_tr]:
            split_map[cid] = "train"
        for cid in ids[n_tr : n_tr + n_val]:
            split_map[cid] = "validation"
        for cid in ids[n_tr + n_val :]:
            split_map[cid] = "test"
    return split_map


def _load_preset_split_map(dataset_name: str, configs_dir: Path) -> Tuple[Dict[str, int] | None, Dict[str, str] | None]:
    """Load official split manifest & label_map if `dataset_name` matches a benchmark preset."""
    key = dataset_name.lower().strip()
    if key in ("cstnet-tls1.3", "cstnet26", "cstnet_tls_1.3"):
        sdir = configs_dir / "splits" / "cstnet_tls_1.3_rq26_v1"
        if (sdir / "label_map.json").is_file() and (sdir / "split_manifest.csv").is_file():
            lm_raw = json.loads((sdir / "label_map.json").read_text(encoding="utf-8"))
            lmap = {k: int(v) for k, v in lm_raw.get("label_to_id", lm_raw).items()}
            smap = {}
            with (sdir / "split_manifest.csv").open("r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    cid = row.get("capture_id") or row.get("relative_path")
                    if cid and "split" in row:
                        smap[cid] = row["split"]
            return lmap, smap
    elif key in ("cipherspectrum", "cipherspectrum_nosii_v1"):
        sdir = configs_dir / "splits" / "cipherspectrum_nosii_v1"
        if (sdir / "label_map.json").is_file() and (sdir / "flows.jsonl.gz").is_file():
            lm_raw = json.loads((sdir / "label_map.json").read_text(encoding="utf-8"))
            lmap = {k: int(v) for k, v in lm_raw.get("label_to_id", lm_raw).items()}
            smap = {}
            with gzip.open(sdir / "flows.jsonl.gz", "rt", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    smap[r["capture_sha256"]] = r["split"]
            return lmap, smap
    return None, None


def run_pcap_preprocessing(
    raw_root: Path,
    output_dir: Path,
    *,
    dataset_name: str = "custom",
    configs_dir: Path,
    tshark_bin: str = "tshark",
    max_packets_per_flow: int = 64,
    min_tcp_packets: int = 3,
    seed: int = 42,
    export_conditions: Tuple[str, ...] = ("drop", "retained"),
) -> Dict[str, Any]:
    """End-to-end preprocessing: Raw `<class>/*.pcap` -> `{drop,retained}/{split}.{fields,index}.csv.gz`."""
    raw_root = Path(raw_root).resolve()
    output_dir = Path(output_dir).resolve()
    configs_dir = Path(configs_dir).resolve()
    if not raw_root.is_dir():
        raise FileNotFoundError(f"Raw PCAP directory not found: {raw_root}")

    schema_yaml = configs_dir / "fields_embedding_configs_v1.yaml"
    pol_file = (
        configs_dir / "sii_cipherspectrum_drop.json"
        if "cipher" in dataset_name.lower()
        else configs_dir / "sii_cstnet26_drop.json"
    )
    drop_policy = load_sii_drop_policy(pol_file)
    retained_fields = load_retained_field_list(schema_yaml)
    drop_fields = list(drop_policy["ptgamoe_candidate_fields"])

    pcap_files = sorted(
        (p for p in raw_root.rglob("*") if p.is_file() and p.suffix.lower() in {".pcap", ".pcapng"}),
        key=lambda p: p.relative_to(raw_root).as_posix(),
    )
    if not pcap_files:
        raise ValueError(f"No .pcap/.pcapng files discovered under {raw_root}")

    preset_lmap, preset_smap = _load_preset_split_map(dataset_name, configs_dir)
    discovered_labels = sorted({p.relative_to(raw_root).parts[0] for p in pcap_files if len(p.relative_to(raw_root).parts) >= 2})
    if not discovered_labels:
        raise ValueError("Expected class subdirectories `<raw_root>/<class_name>/*.pcap`")

    label_map = preset_lmap if preset_lmap is not None else {lbl: i for i, lbl in enumerate(discovered_labels)}
    captures = []
    for p in pcap_files:
        rel = p.relative_to(raw_root).as_posix()
        lbl = Path(rel).parts[0]
        if lbl not in label_map:
            continue
        sha = _sha256_file(p)
        cid = "cap_" + hashlib.sha256((rel + "\0" + sha).encode("utf-8")).hexdigest()[:24]
        captures.append({"path": p, "relative_path": rel, "label": lbl, "sha256": sha, "capture_id": cid})

    if preset_smap is not None:
        split_by_cap = {}
        for c in captures:
            sp = preset_smap.get(c["capture_id"]) or preset_smap.get(c["sha256"]) or preset_smap.get(c["relative_path"])
            if sp is not None:
                split_by_cap[c["capture_id"]] = sp
        if len(split_by_cap) != len(captures):
            split_by_cap = stratified_session_split(captures, seed=seed)
    else:
        split_by_cap = stratified_session_split(captures, seed=seed)

    flows_by_split: Dict[str, List[Tuple[Dict[str, Any], List[Dict[str, Any]], List[bytes], frozenset]]] = {
        "train": [], "validation": [], "test": [],
    }
    for c in captures:
        sp = split_by_cap[c["capture_id"]]
        extracted = extract_bidirectional_flows_from_pcap(
            c["path"],
            capture_id=c["capture_id"],
            label_id=label_map[c["label"]],
            max_packets_per_flow=max_packets_per_flow,
            min_tcp_packets=min_tcp_packets,
        )
        flows_by_split[sp].extend(extracted)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "label_map.json").write_text(
        json.dumps(label_map, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for cond in export_conditions:
        (output_dir / cond).mkdir(parents=True, exist_ok=True)

    summary_counts: Dict[str, Dict[str, int]] = {}
    for sp in ("train", "validation", "test"):
        sp_flows = sorted(flows_by_split[sp], key=lambda item: item[0]["flow_id"])
        summary_counts[sp] = {"flows": len(sp_flows), "packets": 0}

        handles = {}
        writers = {}
        for cond in export_conditions:
            cdir = output_dir / cond
            fh_f = gzip.open(cdir / f"{sp}.fields.csv.gz", "wt", encoding="utf-8", newline="")
            fh_i = gzip.open(cdir / f"{sp}.index.csv.gz", "wt", encoding="utf-8", newline="")
            cols = drop_fields if cond == "drop" else retained_fields
            wf = csv.DictWriter(fh_f, fieldnames=cols)
            wf.writeheader()
            wi = csv.DictWriter(
                fh_i,
                fieldnames=["flow_id", "label_id", "packet_id", "packet_rank", "original_frame_number"],
            )
            wi.writeheader()
            handles[cond] = (fh_f, fh_i)
            writers[cond] = (wf, wi)

        try:
            batch: List[Tuple[Dict[str, Any], List[Dict[str, Any]], List[bytes]]] = []
            used_tuples = set()
            cur_pkts = 0

            def _flush(cur_b):
                if not cur_b:
                    return
                dissected = dissect_flow_batch_pdml(
                    cur_b,
                    tshark_bin=tshark_bin,
                    drop_policy=drop_policy,
                    retained_fields=retained_fields,
                )
                for idx_rows, drop_rows, ret_rows in dissected:
                    summary_counts[sp]["packets"] += len(idx_rows)
                    for cond in export_conditions:
                        wf, wi = writers[cond]
                        f_rows = drop_rows if cond == "drop" else ret_rows
                        for ir, fr in zip(idx_rows, f_rows):
                            wi.writerow(ir)
                            wf.writerow(fr)

            for fmeta, pmeta, rips, bi_key in sp_flows:
                ip_pair = frozenset((rips[0][12:16], rips[0][16:20]))
                if batch and (bi_key in used_tuples or ip_pair in used_tuples or len(batch) >= 64 or cur_pkts + len(rips) > 3000):
                    _flush(batch)
                    batch, used_tuples, cur_pkts = [], set(), 0
                batch.append((fmeta, pmeta, rips))
                used_tuples.add(bi_key)
                used_tuples.add(ip_pair)
                cur_pkts += len(rips)
            _flush(batch)
        finally:
            for fh_f, fh_i in handles.values():
                fh_f.close()
                fh_i.close()

    manifest = {
        "dataset_name": dataset_name,
        "max_packets_per_flow": max_packets_per_flow,
        "min_tcp_packets": min_tcp_packets,
        "num_classes": len(label_map),
        "conditions": list(export_conditions),
        "splits": summary_counts,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
