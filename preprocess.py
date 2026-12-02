"""CLI Entrypoint 1: Preprocess raw PCAP directory into session-disjoint PTGAMoEv2 field tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ptgamoe.preprocessing.pcap_splitter import run_pcap_preprocessing


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert raw `<class_name>/*.pcap` directory into strict w/o SII (`drop`) and w/ SII (`retained`) tables."
    )
    parser.add_argument("--raw-root", type=Path, required=True, help="Root folder containing `<class_name>/*.pcap`")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for `{drop,retained}/*.csv.gz`")
    parser.add_argument(
        "--dataset",
        default="custom",
        help="Dataset preset (`cstnet-tls1.3`, `cipherspectrum`, or `custom`)",
    )
    parser.add_argument(
        "--configs-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "configs",
        help="Directory containing `fields_embedding_configs_v1.yaml` and SII policy JSONs",
    )
    parser.add_argument("--tshark", default="tshark", help="Path or binary name of Wireshark `tshark`")
    parser.add_argument("--prefix-k", type=int, default=64, help="Maximum packets extracted per flow (default: 64)")
    parser.add_argument("--min-tcp-packets", type=int, default=3, help="Minimum TCP packets per valid flow (default: 3)")
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=("drop", "retained"),
        default=["drop", "retained"],
        help="SII conditions to export (`drop` = strict w/o SII, `retained` = w/ SII)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for custom session-disjoint split")
    args = parser.parse_args()

    manifest = run_pcap_preprocessing(
        raw_root=args.raw_root,
        output_dir=args.out_dir,
        dataset_name=args.dataset,
        configs_dir=args.configs_dir,
        tshark_bin=args.tshark,
        max_packets_per_flow=args.prefix_k,
        min_tcp_packets=args.min_tcp_packets,
        seed=args.seed,
        export_conditions=tuple(args.conditions),
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
