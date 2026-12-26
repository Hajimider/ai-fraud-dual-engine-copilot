"""Rule compiler (R01-R11), Wilson 95% gating, dual-engine scoring, daily capacity backtest, and 24-cell net benefit."""

from fraud.policy.backtest import (
    BUDGETS,
    ECONOMIC_GRID_C,
    ECONOMIC_GRID_H,
    ECONOMIC_GRID_U,
    ECONOMIC_GRID_W,
    compute_net_benefit,
    run_fixed_capacity_backtest,
)
from fraud.policy.rules import (
    HARD_WILSON_MIN,
    MIN_RULE_SUPPORT,
    RULE_DEFINITIONS,
    SOFT_WILSON_MIN,
    PolicyPublishError,
    RuleEvaluationResult,
    compile_and_gate_policy,
    compute_training_quantiles,
    evaluate_rules_matrix,
    evaluate_single_policy,
    nearest_rank_quantile,
    wilson_lower_bound,
)

__all__ = [
    "BUDGETS",
    "ECONOMIC_GRID_C",
    "ECONOMIC_GRID_H",
    "ECONOMIC_GRID_U",
    "ECONOMIC_GRID_W",
    "HARD_WILSON_MIN",
    "MIN_RULE_SUPPORT",
    "RULE_DEFINITIONS",
    "SOFT_WILSON_MIN",
    "PolicyPublishError",
    "RuleEvaluationResult",
    "compile_and_gate_policy",
    "compute_net_benefit",
    "compute_training_quantiles",
    "evaluate_rules_matrix",
    "evaluate_single_policy",
    "nearest_rank_quantile",
    "run_fixed_capacity_backtest",
    "wilson_lower_bound",
]
