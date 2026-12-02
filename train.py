"""CLI Entrypoint 2: Train PTGAMoEv2 from scratch with validation early stopping."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np
import torch

from ptgamoe.data.ptg_dataset import instantiate_datasets_from_bundle, load_table_bundle, make_dataloaders
from ptgamoe.engine.losses import compute_class_alpha
from ptgamoe.engine.trainer import train_single_seed
from ptgamoe.models.dual_scale_head import build_ptgamoe_v2_model


TOPOLOGY_SEED_MAP = {42: 1001, 43: 1002, 44: 1003}


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train PTGAMoEv2 on preprocessed packet field tables.")
    p.add_argument("--data-dir", type=Path, required=True, help="Directory containing `{drop,retained}/*.csv.gz` or `*.csv.gz`")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for checkpoints and metrics")
    p.add_argument("--condition", choices=("drop", "retained"), default="drop", help="`drop` (w/o SII) or `retained` (w/ SII)")
    p.add_argument("--prefix-k", type=int, default=64, help="Causal prefix packet cap K (e.g., 5, 8, 16, 32, 64)")
    p.add_argument("--graph-variant", choices=tuple(f"T{i}" for i in range(7)), default="T0", help="PTG topology (`T0`..`T6`)")
    p.add_argument("--fusion-mode", choices=("F0", "F1", "F2"), default="F0", help="MoE fusion (`F0`: soft-gated, `F1`: equal-mean, `F2`: concat-MLP)")
    p.add_argument("--share-backbone", action="store_true", help="Share GAT parameters across experts (`S1` ablation)")
    p.add_argument("--no-field-gates", action="store_true", help="Disable intra-expert sigmoid field gates (`G1` ablation)")
    p.add_argument("--scale-mode", choices=("joint", "packet_only", "stage_only"), default="joint", help="Readout scale mode")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44], help="Random seeds to train")
    p.add_argument("--epochs", type=int, default=80, help="Maximum training epochs per seed")
    p.add_argument("--patience", type=int, default=18, help="Validation early-stopping patience")
    p.add_argument("--batch-flows", type=int, default=32, help="Physical flows per mini-batch (2x grad accum -> 64 effective)")
    p.add_argument("--enc-lr", type=float, default=8.5e-4, help="Base learning rate for PTG packet encoder")
    p.add_argument("--router-lr", type=float, default=3.0e-4, help="Base learning rate for MoE router")
    p.add_argument("--label-map", type=Path, default=None, help="Optional explicit path to `label_map.json`")
    p.add_argument(
        "--schema-yaml",
        type=Path,
        default=Path(__file__).resolve().parent / "configs/fields_embedding_configs_v1.yaml",
        help="Path to master field embedding YAML config",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def run_training(args: argparse.Namespace) -> dict:
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    bundle = load_table_bundle(
        args.data_dir,
        condition=args.condition,
        prefix_k=args.prefix_k,
        schema_yaml_path=args.schema_yaml,
        label_map_path=args.label_map,
        meta_out_dir=out_dir / "meta",
    )
    class_alpha = compute_class_alpha(bundle["frames"]["train"], bundle["num_classes"])

    run_cfg = {
        "data_dir": str(Path(args.data_dir).resolve()),
        "condition": args.condition,
        "prefix_k": args.prefix_k,
        "graph_variant": args.graph_variant,
        "fusion_mode": args.fusion_mode,
        "share_backbone": bool(args.share_backbone),
        "field_gates": not args.no_field_gates,
        "scale_mode": args.scale_mode,
        "num_classes": bundle["num_classes"],
        "class_names": bundle["class_names"],
        "schema_yaml": str(Path(args.schema_yaml).resolve()),
        "label_map": str(args.label_map.resolve()) if args.label_map else None,
        "seeds": list(args.seeds),
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    per_seed = []
    test_logits_list = []
    test_labels_ref = None
    test_fids_ref = None
    n_params = 0

    for seed in args.seeds:
        topo_seed = TOPOLOGY_SEED_MAP.get(seed, 1000 + seed)
        datasets = instantiate_datasets_from_bundle(bundle, graph_variant=args.graph_variant, topology_seed=topo_seed)
        loaders = make_dataloaders(datasets, prefix_k=args.prefix_k, flows_per_batch=args.batch_flows, seed=seed)
        encoder, flow_head = build_ptgamoe_v2_model(
            datasets["train"],
            bundle,
            fusion_mode=args.fusion_mode,
            field_gates=not args.no_field_gates,
            share_backbone=args.share_backbone,
            scale_mode=args.scale_mode,
            device=device,
        )
        n_params = sum(
            p.numel()
            for p in {id(p): p for m in (encoder, flow_head) for p in m.parameters() if p.requires_grad}.values()
        )
        seed_sum, te_m = train_single_seed(
            encoder,
            flow_head,
            loaders,
            class_alpha=class_alpha,
            num_classes=bundle["num_classes"],
            seed=seed,
            scale_mode=args.scale_mode,
            max_epochs=args.epochs,
            patience=args.patience,
            enc_lr=args.enc_lr,
            router_lr=args.router_lr,
            device=device,
            save_ckpt_path=out_dir / f"seed_{seed}.pt",
        )
        per_seed.append(seed_sum)
        test_logits_list.append(te_m["flow_logits"])
        test_labels_ref = te_m["flow_labels"]
        test_fids_ref = te_m["flow_ids"]

    np.savez_compressed(
        out_dir / "predictions.npz",
        seeds=np.asarray(args.seeds, dtype=np.int64),
        test_flow_ids=test_fids_ref,
        test_labels=test_labels_ref,
        test_logits=np.stack(test_logits_list, axis=0),
    )

    f1s = [s["test_f1_macro"] * 100.0 for s in per_seed]
    accs = [s["test_accuracy"] * 100.0 for s in per_seed]
    summary = {
        "parameters": n_params,
        "condition": args.condition,
        "prefix_k": args.prefix_k,
        "graph_variant": args.graph_variant,
        "fusion_mode": args.fusion_mode,
        "scale_mode": args.scale_mode,
        "test_f1_mean_pct": round(float(np.mean(f1s)), 2),
        "test_f1_sd_pct": round(float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0, 2),
        "test_acc_mean_pct": round(float(np.mean(accs)), 2),
        "test_acc_sd_pct": round(float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0, 2),
        "per_seed": per_seed,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[Done] {out_dir.name}: Test Macro-F1 = {summary['test_f1_mean_pct']:.2f}% ± {summary['test_f1_sd_pct']:.2f}% "
        f"| Acc = {summary['test_acc_mean_pct']:.2f}% ({n_params:,} params)",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    run_training(parse_args())
