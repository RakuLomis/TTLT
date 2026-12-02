"""CLI Entrypoint 3: Evaluate saved PTGAMoEv2 checkpoints (`test`, `pfi`, or `latency`)."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from ptgamoe.data.ptg_dataset import instantiate_datasets_from_bundle, load_table_bundle, make_dataloaders
from ptgamoe.engine.evaluator import benchmark_inference_latency, evaluate_model_split
from ptgamoe.engine.interpretability import run_interpretability_audit
from ptgamoe.models.dual_scale_head import build_ptgamoe_v2_model


TOPOLOGY_SEED_MAP = {42: 1001, 43: 1002, 44: 1003}


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate trained PTGAMoEv2 checkpoints.")
    p.add_argument("--ckpt-dir", type=Path, required=True, help="Directory produced by `train.py` containing `run_config.json` & `seed_*.pt`")
    p.add_argument("--data-dir", type=Path, default=None, help="Optional override for dataset directory")
    p.add_argument("--out-dir", type=Path, default=None, help="Output folder (defaults to `<ckpt-dir>/eval_<mode>`)")
    p.add_argument("--mode", choices=("test", "pfi", "latency"), default="test", help="Evaluation mode")
    p.add_argument("--permutations", type=int, default=5, help="Permutations per field/expert for `--mode pfi`")
    p.add_argument("--batch-flows", type=int, default=8, help="Batch size in flows for `--mode latency`")
    p.add_argument("--warmup-batches", type=int, default=10, help="Warmup batches for `--mode latency`")
    p.add_argument("--timed-batches", type=int, default=50, help="Timed batches for `--mode latency`")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def run_evaluation(args: argparse.Namespace) -> dict:
    ckpt_dir = Path(args.ckpt_dir).resolve()
    cfg = json.loads((ckpt_dir / "run_config.json").read_text(encoding="utf-8"))
    data_dir = Path(args.data_dir).resolve() if args.data_dir else Path(cfg["data_dir"])
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (ckpt_dir / f"eval_{args.mode}")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    bundle = load_table_bundle(
        data_dir,
        condition=cfg["condition"],
        prefix_k=int(cfg["prefix_k"]),
        schema_yaml_path=Path(cfg["schema_yaml"]),
        label_map_path=Path(cfg["label_map"]) if cfg.get("label_map") else None,
        meta_out_dir=out_dir / "_meta",
    )

    def _load_seed(seed: int):
        topo_seed = TOPOLOGY_SEED_MAP.get(seed, 1000 + seed)
        datasets = instantiate_datasets_from_bundle(bundle, graph_variant=cfg["graph_variant"], topology_seed=topo_seed)
        enc, hd = build_ptgamoe_v2_model(
            datasets["train"],
            bundle,
            fusion_mode=cfg["fusion_mode"],
            field_gates=bool(cfg["field_gates"]),
            share_backbone=bool(cfg["share_backbone"]),
            scale_mode=cfg["scale_mode"],
            device=device,
        )
        ckpt = torch.load(ckpt_dir / f"seed_{seed}.pt", map_location=device, weights_only=True)
        enc.load_state_dict(ckpt["encoder_state_dict"])
        hd.load_state_dict(ckpt["flow_head_state_dict"])
        return datasets, enc, hd

    seeds = [int(s) for s in cfg["seeds"]]

    if args.mode == "test":
        seed_metrics = []
        per_class_rows = []
        for s in seeds:
            datasets, enc, hd = _load_seed(s)
            loaders = make_dataloaders(datasets, prefix_k=int(cfg["prefix_k"]), flows_per_batch=32, seed=s)
            ev = evaluate_model_split(enc, hd, loaders["test"], bundle["class_names"], device)
            seed_metrics.append({"seed": s, "accuracy": ev["accuracy"] * 100.0, "f1_macro": ev["f1_macro"] * 100.0})
            for r in ev["per_class"]:
                per_class_rows.append({"seed": s, **r})

        with (out_dir / "per_class_test.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_class_rows[0].keys()))
            w.writeheader()
            w.writerows(per_class_rows)

        f1s = [m["f1_macro"] for m in seed_metrics]
        accs = [m["accuracy"] for m in seed_metrics]
        res = {
            "mode": "test",
            "test_f1_mean_pct": round(float(np.mean(f1s)), 2),
            "test_f1_sd_pct": round(float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0, 2),
            "test_acc_mean_pct": round(float(np.mean(accs)), 2),
            "test_acc_sd_pct": round(float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0, 2),
            "per_seed": seed_metrics,
        }
        (out_dir / "eval_test_summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(res, indent=2))
        return res

    if args.mode == "pfi":
        datasets_ref = instantiate_datasets_from_bundle(bundle, graph_variant=cfg["graph_variant"], topology_seed=1001)
        models_by_seed: Dict[int, Tuple] = {}
        for s in seeds:
            _, enc, hd = _load_seed(s)
            models_by_seed[s] = (enc, hd)
        res = run_interpretability_audit(
            dataset_name=data_dir.name,
            ds_test=datasets_ref["test"],
            raw_test=bundle["raw_by_split"]["test"],
            models_by_seed=models_by_seed,
            num_classes=bundle["num_classes"],
            out_dir=out_dir,
            num_permutations=args.permutations,
            prefix_k=int(cfg["prefix_k"]),
            device=device,
        )
        print(json.dumps(res, indent=2))
        return res

    # args.mode == "latency"
    datasets, enc, hd = _load_seed(seeds[0])
    res = benchmark_inference_latency(
        enc,
        hd,
        datasets["test"],
        num_classes=bundle["num_classes"],
        prefix_k=int(cfg["prefix_k"]),
        batch_flows=args.batch_flows,
        warmup_batches=args.warmup_batches,
        timed_batches=args.timed_batches,
        device=device,
    )
    (out_dir / "latency_summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    run_evaluation(parse_args())
