"""Training, evaluation, latency profiling, and NGI/PFI interpretability engine."""

from ptgamoe.engine.evaluator import (
    benchmark_inference_latency,
    compute_metrics_from_cm,
    compute_per_class_metrics,
    evaluate_model_split,
    paired_bootstrap_ci_pp,
)
from ptgamoe.engine.interpretability import run_interpretability_audit
from ptgamoe.engine.losses import FocalLoss, compute_class_alpha, field_gate_entropy, router_anticollapse_loss
from ptgamoe.engine.trainer import make_stabilized_optimizer, run_one_epoch, set_epoch_lr, set_seed, train_single_seed

__all__ = [
    "FocalLoss",
    "compute_class_alpha",
    "field_gate_entropy",
    "router_anticollapse_loss",
    "set_seed",
    "make_stabilized_optimizer",
    "set_epoch_lr",
    "run_one_epoch",
    "train_single_seed",
    "compute_metrics_from_cm",
    "compute_per_class_metrics",
    "evaluate_model_split",
    "paired_bootstrap_ci_pp",
    "benchmark_inference_latency",
    "run_interpretability_audit",
]
