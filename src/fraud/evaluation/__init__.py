"""Frozen 80-case AI evaluation harness and paired statistical testing (McNemar + Stratified Bootstrap)."""

from fraud.evaluation.benchmark import (
    BENCHMARK_SEED,
    STRATA_ORDER,
    ensure_frozen_benchmark_files,
    generate_frozen_benchmark,
    load_frozen_benchmark,
)
from fraud.evaluation.runner import run_ai_evaluation
from fraud.evaluation.stats import (
    exact_mcnemar_test,
    paired_evaluation_comparison,
    stratified_paired_bootstrap_ci,
)

__all__ = [
    "BENCHMARK_SEED",
    "STRATA_ORDER",
    "ensure_frozen_benchmark_files",
    "exact_mcnemar_test",
    "generate_frozen_benchmark",
    "load_frozen_benchmark",
    "paired_evaluation_comparison",
    "run_ai_evaluation",
    "stratified_paired_bootstrap_ci",
]
