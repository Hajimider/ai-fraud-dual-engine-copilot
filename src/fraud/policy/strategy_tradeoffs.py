"""Multi-capacity strategy trade-off, cost sensitivity, time-block stability, and review-queue audit.

Evaluates fraud decisioning strategies on out-of-sample blind-test transactions (Block 5-6)
without modifying any frozen model or policy artifacts:
- Distinguishes dual-engine risk ranking score (`q_score`) from Platt-calibrated probability (`pd_cal`).
- Distinguishes offline backtest replay from live production performance.
- Distinguishes `TransactionAmt` exposure proxy from realized net chargeback recovery.
- Explicitly audits failed hard rules (`R01-R03`) under the Wilson 95% lower-bound gate vs. an
  ungated counterfactual, and surfaces negative-ROI / high-friction operating regimes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from fraud.policy.backtest import _aggregate_counts, _metrics_from_counts, _select_top_k_indices
from fraud.policy.rules import (
    HARD_RULE_IDS,
    RULE_DEFINITIONS,
    compute_dual_engine_arrays,
    evaluate_rules_matrix,
)

CAPACITIES: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05)
MANUAL_REVIEW_COSTS: tuple[float, ...] = (5.0, 10.0, 20.0)
FALSE_BLOCK_FRICTION_COSTS: tuple[float, ...] = (10.0, 25.0, 50.0)
LOSS_RECOVERY_FACTORS: tuple[float, ...] = (0.35, 0.55, 0.75)
REVIEW_FRICTION_WEIGHT: float = 0.20

STRATEGIES: tuple[str, ...] = (
    "model_only",
    "dual_engine_model_plus_r09",
    "hard_rules_gated_r01_r03",
    "hard_rules_forced_ungated_r01_r03",
)

REVIEW_QUEUE_COLUMNS: tuple[str, ...] = (
    "case_bucket",
    "transaction_id",
    "block",
    "day",
    "amount_proxy",
    "risk_score",
    "calibrated_pd",
    "r09_boost_applied",
    "triggered_rules",
    "ungated_hard_rules_hit",
    "recommended_action",
    "offline_label_audit_only",
    "selection_rationale",
    "analyst_verdict",
    "confirmed_fraud_flag",
    "customer_friction_flag",
    "disposition_notes",
)


@dataclass(frozen=True)
class StrategyTradeoffResult:
    """Structured output of the multi-capacity strategy trade-off and cost-sensitivity audit."""

    sensitivity_df: pd.DataFrame
    operating_summary_df: pd.DataFrame
    rule_gate_audit_df: pd.DataFrame
    negative_roi_summary_df: pd.DataFrame
    time_block_stability_df: pd.DataFrame
    review_friction_weight: float
    total_blind_tx: int
    total_blind_fraud: int
    total_blind_fraud_amt: float


def compute_economic_value_proxy(
    *,
    reject_fraud_amt: float,
    review_fraud_amt: float,
    review_count: int,
    reject_good_count: int,
    review_good_count: int,
    manual_review_cost: float,
    false_block_friction_cost: float,
    loss_recovery_factor: float,
    review_friction_weight: float = REVIEW_FRICTION_WEIGHT,
) -> dict[str, Any]:
    """Compute transparent exposure-proxy economic value under explicit cost assumptions.

    Formula:
        gross_recovered_exposure_proxy = loss_recovery_factor * (reject_fraud_amt + review_fraud_amt)
        review_ops_cost                = manual_review_cost * review_count
        friction_cost                  = false_block_friction_cost * (
                                             reject_good_count
                                             + review_friction_weight * review_good_count
                                         )
        net_economic_value_proxy       = gross_recovered_exposure_proxy - review_ops_cost - friction_cost
    """
    gross_recovered = float(loss_recovery_factor) * (
        float(reject_fraud_amt) + float(review_fraud_amt)
    )
    review_ops_cost = float(manual_review_cost) * int(review_count)
    friction_cost = float(false_block_friction_cost) * (
        int(reject_good_count) + float(review_friction_weight) * int(review_good_count)
    )
    total_cost = review_ops_cost + friction_cost
    net_value = gross_recovered - total_cost
    roi_ratio = round(net_value / total_cost, 4) if total_cost > 0 else None
    return {
        "gross_recovered_exposure_proxy": round(gross_recovered, 2),
        "review_ops_cost": round(review_ops_cost, 2),
        "friction_cost": round(friction_cost, 2),
        "total_intervention_cost": round(total_cost, 2),
        "net_economic_value_proxy": round(net_value, 2),
        "roi_ratio": roi_ratio,
        "is_negative_roi": bool(net_value < 0.0),
    }


def _cutoff_stats(cutoffs: list[float]) -> dict[str, float | None]:
    if not cutoffs:
        return {
            "daily_cutoff_score_min": None,
            "daily_cutoff_score_p10": None,
            "daily_cutoff_score_median": None,
            "daily_cutoff_score_p90": None,
            "daily_cutoff_score_max": None,
            "daily_cutoff_score_std": None,
        }
    arr = np.asarray(cutoffs, dtype=np.float64)
    return {
        "daily_cutoff_score_min": round(float(np.min(arr)), 6),
        "daily_cutoff_score_p10": round(float(np.percentile(arr, 10)), 6),
        "daily_cutoff_score_median": round(float(np.median(arr)), 6),
        "daily_cutoff_score_p90": round(float(np.percentile(arr, 90)), 6),
        "daily_cutoff_score_max": round(float(np.max(arr)), 6),
        "daily_cutoff_score_std": round(float(np.std(arr)), 6),
    }


def _build_rule_gate_audit(
    blind_df: pd.DataFrame,
    hits_map: dict[str, np.ndarray],
    policy_config: dict[str, Any],
) -> pd.DataFrame:
    """Combine Block 4 policy-slice Wilson gate results with Block 5-6 blind-test rule behavior."""
    y = blind_df["isFraud"].to_numpy(dtype=np.int64)
    amt = blind_df["TransactionAmt"].to_numpy(dtype=np.float64)
    policy_rules_by_id = {r["rule_id"]: r for r in policy_config.get("rules", [])}

    rows: list[dict[str, Any]] = []
    for meta in RULE_DEFINITIONS:
        rid = meta["rule_id"]
        pr = policy_rules_by_id.get(rid, {})
        mask = hits_map[rid]
        blind_support = int(np.sum(mask))
        blind_bad = int(np.sum(mask & (y == 1)))
        blind_good = blind_support - blind_bad
        blind_precision = round(blind_bad / blind_support, 6) if blind_support > 0 else None
        blind_fraud_amt = round(float(np.sum(amt[mask & (y == 1)])), 2)

        rows.append(
            {
                "rule_id": rid,
                "tier": meta["tier"],
                "expression": meta["expression"],
                "policy_slice_support": int(pr.get("support", 0)),
                "policy_slice_bad_hits": int(pr.get("bad_hits", 0)),
                "policy_slice_precision": pr.get("precision"),
                "policy_slice_wilson_95_lb": float(pr.get("wilson_95_lb", 0.0)),
                "gate_enabled": bool(pr.get("enabled", False)),
                "gate_disable_reason": pr.get("disable_reason") or "PASSED",
                "blind_test_hits": blind_support,
                "blind_test_fraud_hits": blind_bad,
                "blind_test_good_hits": blind_good,
                "blind_test_precision": blind_precision,
                "blind_test_fraud_amt_proxy": blind_fraud_amt,
            }
        )
    return pd.DataFrame(rows)


def _strategy_gate_status(strategy: str, policy_config: dict[str, Any]) -> str:
    enabled_hard = policy_config.get("enabled_hard_rules", [])
    enabled_soft = policy_config.get("enabled_soft_rules", [])
    if strategy == "model_only":
        return "MODEL_RANKING_ONLY (Platt-calibrated score)"
    if strategy == "dual_engine_model_plus_r09":
        soft_str = ",".join(enabled_soft) if enabled_soft else "NONE"
        hard_str = ",".join(enabled_hard) if enabled_hard else "NONE"
        return f"WILSON_GATED (hard={hard_str}; soft={soft_str} +0.05 boost)"
    if strategy == "hard_rules_gated_r01_r03":
        hard_str = ",".join(enabled_hard) if enabled_hard else "NONE (R01-R03 all failed Wilson gate)"
        return f"WILSON_GATED_HARD_ONLY (enabled={hard_str})"
    if strategy == "hard_rules_forced_ungated_r01_r03":
        return "UNGATED_COUNTERFACTUAL (R01-R03 forced without Wilson gate)"
    return "UNKNOWN"


def simulate_strategy_tradeoffs(
    blind_df: pd.DataFrame,
    blind_features_df: pd.DataFrame,
    blind_calibrated_pd: np.ndarray,
    policy_config: dict[str, Any],
    *,
    capacities: tuple[float, ...] = CAPACITIES,
    manual_review_costs: tuple[float, ...] = MANUAL_REVIEW_COSTS,
    false_block_friction_costs: tuple[float, ...] = FALSE_BLOCK_FRICTION_COSTS,
    loss_recovery_factors: tuple[float, ...] = LOSS_RECOVERY_FACTORS,
    review_friction_weight: float = REVIEW_FRICTION_WEIGHT,
) -> StrategyTradeoffResult:
    """Run multi-capacity strategy comparison, cost sensitivity grid, and time-block stability."""
    if len(blind_df) == 0:
        raise ValueError("Blind test DataFrame is empty")

    y = blind_df["isFraud"].to_numpy(dtype=np.int64)
    amt = blind_df["TransactionAmt"].to_numpy(dtype=np.float64)
    ts = blind_df["TransactionDT"].to_numpy(dtype=np.int64)
    tx_id = blind_df["TransactionID"].to_numpy(dtype=np.int64)
    days = blind_df["day"].to_numpy(dtype=np.int64)
    blocks = blind_df["block"].to_numpy(dtype=np.int64)
    pd_cal = np.asarray(blind_calibrated_pd, dtype=np.float64)

    hits_map = evaluate_rules_matrix(blind_features_df, policy_config["quantiles"])
    enabled_hard = list(policy_config.get("enabled_hard_rules", []))
    enabled_soft = list(policy_config.get("enabled_soft_rules", []))
    h_gated, _, q_gated = compute_dual_engine_arrays(pd_cal, hits_map, enabled_hard, enabled_soft)

    h_ungated = np.zeros(len(blind_df), dtype=bool)
    for rid in HARD_RULE_IDS:
        h_ungated |= hits_map[rid]

    unique_days = sorted(int(d) for d in np.unique(days))
    day_to_indices: dict[int, np.ndarray] = {d: np.flatnonzero(days == d) for d in unique_days}
    day_to_block: dict[int, int] = {d: int(blocks[day_to_indices[d][0]]) for d in unique_days}
    unique_blocks = sorted(int(b) for b in np.unique(blocks))

    rule_gate_audit_df = _build_rule_gate_audit(blind_df, hits_map, policy_config)

    operating_rows: list[dict[str, Any]] = []
    # Map (time_scope, capacity, strategy) -> metrics + cutoff stats
    scope_metrics: dict[tuple[str, float, str], dict[str, Any]] = {}

    for cap in capacities:
        for strategy in STRATEGIES:
            rej_all = np.zeros(len(blind_df), dtype=bool)
            rev_all = np.zeros(len(blind_df), dtype=bool)
            daily_cutoffs_by_scope: dict[str, list[float]] = {"ALL_BLIND_5_6": []}
            for blk in unique_blocks:
                daily_cutoffs_by_scope[f"BLOCK_{blk}"] = []

            total_cap_by_scope: dict[str, int] = {"ALL_BLIND_5_6": 0}
            for blk in unique_blocks:
                total_cap_by_scope[f"BLOCK_{blk}"] = 0

            for d in unique_days:
                idx = day_to_indices[d]
                blk = day_to_block[d]
                blk_scope = f"BLOCK_{blk}"
                day_n = len(idx)
                k = math.floor(cap * day_n)
                total_cap_by_scope["ALL_BLIND_5_6"] += k
                total_cap_by_scope[blk_scope] += k

                if strategy == "model_only":
                    cand_pos = np.arange(day_n, dtype=np.int64)
                    chosen_local = _select_top_k_indices(
                        cand_pos, pd_cal[idx], ts[idx], tx_id[idx], k
                    )
                    if len(chosen_local) > 0:
                        chosen_global = idx[chosen_local]
                        rev_all[chosen_global] = True
                        cutoff_val = float(np.min(pd_cal[chosen_global]))
                        daily_cutoffs_by_scope["ALL_BLIND_5_6"].append(cutoff_val)
                        daily_cutoffs_by_scope[blk_scope].append(cutoff_val)
                elif strategy == "dual_engine_model_plus_r09":
                    rej_local = h_gated[idx] > 0
                    rej_all[idx[rej_local]] = True
                    cand_pos = np.flatnonzero(~rej_local)
                    chosen_local = _select_top_k_indices(
                        cand_pos, q_gated[idx], ts[idx], tx_id[idx], k
                    )
                    if len(chosen_local) > 0:
                        chosen_global = idx[chosen_local]
                        rev_all[chosen_global] = True
                        cutoff_val = float(np.min(q_gated[chosen_global]))
                        daily_cutoffs_by_scope["ALL_BLIND_5_6"].append(cutoff_val)
                        daily_cutoffs_by_scope[blk_scope].append(cutoff_val)
                elif strategy == "hard_rules_gated_r01_r03":
                    rej_all[idx[h_gated[idx] > 0]] = True
                elif strategy == "hard_rules_forced_ungated_r01_r03":
                    rej_all[idx[h_ungated[idx]]] = True

            scopes: list[tuple[str, np.ndarray]] = [
                ("ALL_BLIND_5_6", np.ones(len(blind_df), dtype=bool))
            ]
            for blk in unique_blocks:
                scopes.append((f"BLOCK_{blk}", blocks == blk))

            gate_status = _strategy_gate_status(strategy, policy_config)
            for scope_name, scope_mask in scopes:
                counts = _aggregate_counts(
                    y[scope_mask], amt[scope_mask], rej_all[scope_mask], rev_all[scope_mask]
                )
                metrics = _metrics_from_counts(counts)
                cstats = _cutoff_stats(daily_cutoffs_by_scope[scope_name])
                row = {
                    "time_scope": scope_name,
                    "capacity_pct": round(cap * 100.0, 2),
                    "capacity_rate": cap,
                    "strategy": strategy,
                    "rule_gate_status": gate_status,
                    "daily_review_capacity_total": total_cap_by_scope[scope_name],
                    "fraud_base_rate": round(
                        metrics["total_fraud"] / metrics["total_tx"], 6
                    )
                    if metrics["total_tx"] > 0
                    else None,
                    "total_tx": metrics["total_tx"],
                    "total_fraud": metrics["total_fraud"],
                    "total_fraud_amt_proxy": metrics["total_fraud_amt"],
                    "reject_count": metrics["reject_count"],
                    "reject_fraud_count": metrics["reject_fraud_count"],
                    "reject_good_count": metrics["reject_good_count"],
                    "reject_fraud_amt_proxy": metrics["reject_fraud_amt"],
                    "review_count": metrics["review_count"],
                    "review_fraud_count": metrics["review_fraud_count"],
                    "review_good_count": metrics["review_good_count"],
                    "review_fraud_amt_proxy": metrics["review_fraud_amt"],
                    "intervened_count": metrics["intervened_count"],
                    "intervened_fraud_count": metrics["intervened_fraud_count"],
                    "intervened_good_count": metrics["intervened_good_count"],
                    "intervened_fraud_amt_proxy": metrics["intervened_fraud_amt"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "fpr": metrics["fpr"],
                    "captured_amount_share": metrics["captured_amount_share"],
                    **cstats,
                }
                operating_rows.append(row)
                scope_metrics[(scope_name, cap, strategy)] = row

    operating_summary_df = pd.DataFrame(operating_rows)

    # Expand across the 3x3x3 cost-parameter sensitivity grid
    sensitivity_rows: list[dict[str, Any]] = []
    for (scope_name, cap, strategy), op in scope_metrics.items():
        base_op = scope_metrics[(scope_name, cap, "model_only")]
        for rev_cost in manual_review_costs:
            for fric_cost in false_block_friction_costs:
                for rec_factor in loss_recovery_factors:
                    econ = compute_economic_value_proxy(
                        reject_fraud_amt=op["reject_fraud_amt_proxy"],
                        review_fraud_amt=op["review_fraud_amt_proxy"],
                        review_count=op["review_count"],
                        reject_good_count=op["reject_good_count"],
                        review_good_count=op["review_good_count"],
                        manual_review_cost=rev_cost,
                        false_block_friction_cost=fric_cost,
                        loss_recovery_factor=rec_factor,
                        review_friction_weight=review_friction_weight,
                    )
                    base_econ = compute_economic_value_proxy(
                        reject_fraud_amt=base_op["reject_fraud_amt_proxy"],
                        review_fraud_amt=base_op["review_fraud_amt_proxy"],
                        review_count=base_op["review_count"],
                        reject_good_count=base_op["reject_good_count"],
                        review_good_count=base_op["review_good_count"],
                        manual_review_cost=rev_cost,
                        false_block_friction_cost=fric_cost,
                        loss_recovery_factor=rec_factor,
                        review_friction_weight=review_friction_weight,
                    )
                    delta_vs_model = round(
                        econ["net_economic_value_proxy"] - base_econ["net_economic_value_proxy"], 2
                    )
                    sensitivity_rows.append(
                        {
                            "time_scope": scope_name,
                            "capacity_pct": op["capacity_pct"],
                            "strategy": strategy,
                            "rule_gate_status": op["rule_gate_status"],
                            "manual_review_cost": rev_cost,
                            "false_block_friction_cost": fric_cost,
                            "loss_recovery_factor": rec_factor,
                            "review_friction_weight": review_friction_weight,
                            "total_tx": op["total_tx"],
                            "total_fraud": op["total_fraud"],
                            "total_fraud_amt_proxy": op["total_fraud_amt_proxy"],
                            "reject_count": op["reject_count"],
                            "reject_good_count": op["reject_good_count"],
                            "review_count": op["review_count"],
                            "review_good_count": op["review_good_count"],
                            "intervened_fraud_count": op["intervened_fraud_count"],
                            "intervened_fraud_amt_proxy": op["intervened_fraud_amt_proxy"],
                            "precision": op["precision"],
                            "recall": op["recall"],
                            "fpr": op["fpr"],
                            "captured_amount_share": op["captured_amount_share"],
                            "daily_cutoff_score_median": op["daily_cutoff_score_median"],
                            "daily_cutoff_score_p10": op["daily_cutoff_score_p10"],
                            "daily_cutoff_score_p90": op["daily_cutoff_score_p90"],
                            "daily_cutoff_score_std": op["daily_cutoff_score_std"],
                            "gross_recovered_exposure_proxy": econ[
                                "gross_recovered_exposure_proxy"
                            ],
                            "review_ops_cost": econ["review_ops_cost"],
                            "friction_cost": econ["friction_cost"],
                            "total_intervention_cost": econ["total_intervention_cost"],
                            "net_economic_value_proxy": econ["net_economic_value_proxy"],
                            "roi_ratio": econ["roi_ratio"],
                            "is_negative_roi": econ["is_negative_roi"],
                            "delta_net_value_vs_model_only": delta_vs_model,
                        }
                    )

    sensitivity_df = pd.DataFrame(sensitivity_rows)

    # Summarize negative-ROI regimes on ALL_BLIND_5_6
    all_sens = sensitivity_df[sensitivity_df["time_scope"] == "ALL_BLIND_5_6"]
    neg_rows: list[dict[str, Any]] = []
    for cap in capacities:
        cap_pct = round(cap * 100.0, 2)
        for strategy in STRATEGIES:
            sub = all_sens[
                (all_sens["capacity_pct"] == cap_pct) & (all_sens["strategy"] == strategy)
            ]
            n_cells = len(sub)
            n_neg = int(sub["is_negative_roi"].sum())
            worst_row = sub.loc[sub["net_economic_value_proxy"].idxmin()]
            best_row = sub.loc[sub["net_economic_value_proxy"].idxmax()]
            # Base case: mid-point of grid ($10 review, $25 friction, 0.55 recovery) if present
            mid_mask = (
                (sub["manual_review_cost"] == 10.0)
                & (sub["false_block_friction_cost"] == 25.0)
                & (sub["loss_recovery_factor"] == 0.55)
            )
            mid_val = (
                float(sub.loc[mid_mask, "net_economic_value_proxy"].iloc[0])
                if mid_mask.any()
                else float(sub["net_economic_value_proxy"].median())
            )
            neg_rows.append(
                {
                    "capacity_pct": cap_pct,
                    "strategy": strategy,
                    "total_cost_cells": n_cells,
                    "negative_roi_cells": n_neg,
                    "negative_roi_share": round(n_neg / n_cells, 4) if n_cells > 0 else 0.0,
                    "base_case_net_value_proxy": round(mid_val, 2),
                    "worst_net_value_proxy": round(float(worst_row["net_economic_value_proxy"]), 2),
                    "worst_regime_params": (
                        f"rev=${worst_row['manual_review_cost']:.0f}, "
                        f"fric=${worst_row['false_block_friction_cost']:.0f}, "
                        f"rec={worst_row['loss_recovery_factor']:.2f}"
                    ),
                    "best_net_value_proxy": round(float(best_row["net_economic_value_proxy"]), 2),
                    "best_regime_params": (
                        f"rev=${best_row['manual_review_cost']:.0f}, "
                        f"fric=${best_row['false_block_friction_cost']:.0f}, "
                        f"rec={best_row['loss_recovery_factor']:.2f}"
                    ),
                }
            )
    negative_roi_summary_df = pd.DataFrame(neg_rows)

    # Time-block stability table (Block 5 vs Block 6 for ranking strategies)
    block_rows = operating_summary_df[
        (operating_summary_df["time_scope"] != "ALL_BLIND_5_6")
        & (operating_summary_df["strategy"].isin(["model_only", "dual_engine_model_plus_r09"]))
    ].copy()

    return StrategyTradeoffResult(
        sensitivity_df=sensitivity_df,
        operating_summary_df=operating_summary_df,
        rule_gate_audit_df=rule_gate_audit_df,
        negative_roi_summary_df=negative_roi_summary_df,
        time_block_stability_df=block_rows,
        review_friction_weight=review_friction_weight,
        total_blind_tx=int(len(blind_df)),
        total_blind_fraud=int(np.sum(y == 1)),
        total_blind_fraud_amt=round(float(np.sum(amt[y == 1])), 2),
    )


def build_review_queue_and_error_cases(
    blind_df: pd.DataFrame,
    blind_features_df: pd.DataFrame,
    blind_calibrated_pd: np.ndarray,
    policy_config: dict[str, Any],
    *,
    capacity: float = 0.01,
    top_queue_n: int = 30,
    fp_n: int = 25,
    fn_n: int = 20,
) -> pd.DataFrame:
    """Export auditable Risk-Ops review queue plus representative FP and FN failure cases.

    All selected cases are unique by `transaction_id` and tagged with `case_bucket` in:
    - `REVIEW_QUEUE_TOP`: highest-scoring dual-engine review queue items at the target capacity.
    - `AUDIT_FALSE_POSITIVE`: highest-score legitimate transactions routed to review (customer friction).
    - `AUDIT_FALSE_NEGATIVE`: highest-amount missed fraud transactions left in APPROVE.
    """
    if len(blind_df) == 0:
        raise ValueError("Blind test DataFrame is empty")

    y = blind_df["isFraud"].to_numpy(dtype=np.int64)
    amt = blind_df["TransactionAmt"].to_numpy(dtype=np.float64)
    ts = blind_df["TransactionDT"].to_numpy(dtype=np.int64)
    tx_id = blind_df["TransactionID"].to_numpy(dtype=np.int64)
    days = blind_df["day"].to_numpy(dtype=np.int64)
    blocks = blind_df["block"].to_numpy(dtype=np.int64)
    pd_cal = np.asarray(blind_calibrated_pd, dtype=np.float64)

    hits_map = evaluate_rules_matrix(blind_features_df, policy_config["quantiles"])
    enabled_hard = list(policy_config.get("enabled_hard_rules", []))
    enabled_soft = list(policy_config.get("enabled_soft_rules", []))
    h_gated, s_gated, q_gated = compute_dual_engine_arrays(
        pd_cal, hits_map, enabled_hard, enabled_soft
    )

    unique_days = sorted(int(d) for d in np.unique(days))
    rej_all = np.zeros(len(blind_df), dtype=bool)
    rev_all = np.zeros(len(blind_df), dtype=bool)

    for d in unique_days:
        idx = np.flatnonzero(days == d)
        k = math.floor(capacity * len(idx))
        rej_local = h_gated[idx] > 0
        rej_all[idx[rej_local]] = True
        cand_pos = np.flatnonzero(~rej_local)
        chosen_local = _select_top_k_indices(cand_pos, q_gated[idx], ts[idx], tx_id[idx], k)
        if len(chosen_local) > 0:
            rev_all[idx[chosen_local]] = True

    def _enabled_rules_str(pos: int) -> str:
        fired = [rid for rid in (enabled_hard + enabled_soft) if bool(hits_map[rid][pos])]
        return "|".join(sorted(fired)) if fired else "NONE"

    def _ungated_hard_str(pos: int) -> str:
        fired = [rid for rid in HARD_RULE_IDS if bool(hits_map[rid][pos])]
        return "|".join(sorted(fired)) if fired else "NONE"

    def _make_record(pos: int, bucket: str, rationale: str) -> dict[str, Any]:
        if rej_all[pos]:
            action = "HARD_REJECT"
        elif rev_all[pos]:
            action = "MANUAL_REVIEW"
        else:
            action = "APPROVE"
        r09_boost = round(float(q_gated[pos] - pd_cal[pos]), 6)
        return {
            "case_bucket": bucket,
            "transaction_id": int(tx_id[pos]),
            "block": int(blocks[pos]),
            "day": int(days[pos]),
            "amount_proxy": round(float(amt[pos]), 2),
            "risk_score": round(float(q_gated[pos]), 6),
            "calibrated_pd": round(float(pd_cal[pos]), 6),
            "r09_boost_applied": r09_boost,
            "triggered_rules": _enabled_rules_str(pos),
            "ungated_hard_rules_hit": _ungated_hard_str(pos),
            "recommended_action": action,
            "offline_label_audit_only": "FRAUD" if int(y[pos]) == 1 else "LEGITIMATE",
            "selection_rationale": rationale,
            "analyst_verdict": "",
            "confirmed_fraud_flag": "",
            "customer_friction_flag": "",
            "disposition_notes": "",
        }

    used_positions: set[int] = set()
    records: list[dict[str, Any]] = []

    # 1. REVIEW_QUEUE_TOP: highest-ranked dual-engine review items at target capacity
    review_pos = np.flatnonzero(rev_all | rej_all)
    if len(review_pos) > 0:
        order_top = np.lexsort((tx_id[review_pos], -amt[review_pos], -q_gated[review_pos]))
        for pos in review_pos[order_top[:top_queue_n]]:
            p = int(pos)
            used_positions.add(p)
            boost_note = "with R09 +0.05 boost" if s_gated[p] > 0 else "model ranking only"
            records.append(
                _make_record(
                    p,
                    "REVIEW_QUEUE_TOP",
                    f"Top {capacity * 100:.1f}% daily review queue ({boost_note})",
                )
            )

    # 2. AUDIT_FALSE_POSITIVE: high-score legitimate transactions routed to review (good customer friction)
    fp_candidates = np.flatnonzero((rev_all | rej_all) & (y == 0))
    fp_candidates = np.array([p for p in fp_candidates if int(p) not in used_positions], dtype=np.int64)
    if len(fp_candidates) > 0:
        order_fp = np.lexsort((tx_id[fp_candidates], -amt[fp_candidates], -q_gated[fp_candidates]))
        for pos in fp_candidates[order_fp[:fp_n]]:
            p = int(pos)
            used_positions.add(p)
            records.append(
                _make_record(
                    p,
                    "AUDIT_FALSE_POSITIVE",
                    f"High-score legitimate tx in {capacity * 100:.1f}% queue (customer friction audit)",
                )
            )

    # 3. AUDIT_FALSE_NEGATIVE: high-amount missed frauds left in APPROVE
    fn_candidates = np.flatnonzero((~rev_all) & (~rej_all) & (y == 1))
    fn_candidates = np.array([p for p in fn_candidates if int(p) not in used_positions], dtype=np.int64)
    if len(fn_candidates) > 0:
        order_fn = np.lexsort((tx_id[fn_candidates], -q_gated[fn_candidates], -amt[fn_candidates]))
        for pos in fn_candidates[order_fn[:fn_n]]:
            p = int(pos)
            used_positions.add(p)
            records.append(
                _make_record(
                    p,
                    "AUDIT_FALSE_NEGATIVE",
                    f"High-amount missed fraud below {capacity * 100:.1f}% daily cutoff (exposure audit)",
                )
            )

    return pd.DataFrame(records, columns=list(REVIEW_QUEUE_COLUMNS))


def _fmt_pct(val: float | None, digits: int = 2) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "N/A"
    return f"{val * 100:.{digits}f}%"


def _fmt_money(val: float | None) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "N/A"
    return f"${val:,.2f}"


def _fmt_num(val: float | None, digits: int = 4) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "N/A"
    return f"{val:.{digits}f}"


def render_tradeoff_markdown_report(
    result: StrategyTradeoffResult,
    queue_df: pd.DataFrame,
    *,
    run_id: str,
    policy_version: str,
    bundle_version: str,
    mode: str,
    sensitivity_csv_rel: str = "artifacts/policy_cost_capacity_sensitivity.csv",
    queue_csv_rel: str = "artifacts/review_queue_and_error_cases_sample.csv",
) -> str:
    """Render a concise, auditable Markdown business trade-off report with clean GFM tables."""
    lines: list[str] = []
    lines.append("# Fraud Decisioning Strategy Trade-Off, Cost Sensitivity & Error Audit Report")
    lines.append("")
    lines.append(
        f"- **Run Scope**: `mode={mode}` | `run_id={run_id}` | `bundle_version={bundle_version}` | `policy_version={policy_version}`"
    )
    lines.append(
        f"- **Out-of-Sample Blind Test (Block 5-6)**: `{result.total_blind_tx:,}` transactions, "
        f"`{result.total_blind_fraud:,}` frauds (`{result.total_blind_fraud / result.total_blind_tx * 100:.3f}%`), "
        f"total fraud `TransactionAmt` exposure proxy `{_fmt_money(result.total_blind_fraud_amt)}`"
    )
    lines.append(f"- **Sensitivity Grid CSV**: `{sensitivity_csv_rel}`")
    lines.append(f"- **Auditable Review Queue & Error Sample CSV**: `{queue_csv_rel}`")
    lines.append("")

    # Section 1: Measurement boundaries
    lines.append("## 1. Measurement Boundaries & Methodological Guardrails")
    lines.append("")
    lines.append("| Dimension | What This Audit Measures | What It Does NOT Claim |")
    lines.append("| :--- | :--- | :--- |")
    lines.append(
        "| **Score Semantics** | `calibrated_pd` is LightGBM Platt-calibrated probability on Block 4 (days 0-9); `risk_score` (`q_score = min(1, calibrated_pd + 0.05 * R09)`) is an operational **risk ranking score**. | `q_score` is **not** a calibrated posterior probability; adding `+0.05` intentionally shifts ranking priority for R09 hits. |"
    )
    lines.append(
        "| **Evaluation Regime** | Offline point-in-time replay on Block 5-6 (`available_at < t` with 7-day label maturity) under fixed daily review capacities `K = floor(b * N_day)`. | Not a live production A/B test; real ops latency, analyst fatigue, and adversarial adaptation are outside offline replay. |"
    )
    lines.append(
        "| **Economic Proxy** | `TransactionAmt` scaled by `loss_recovery_factor` (`0.35 / 0.55 / 0.75`), minus `manual_review_cost` (`$5 / $10 / $20`) and `false_block_friction_cost` (`$10 / $25 / $50`; `100%` on hard auto-blocks, `20%` on manual review false positives). | `TransactionAmt` is an **exposure proxy**, not net chargeback profit (interchange, dispute fees, representment recovery, and long-term customer LTV churn vary by issuer). |"
    )
    lines.append("")

    # Section 2: Rule-gate audit
    lines.append("## 2. Rule-Gate Audit: Why Hard Rules `R01-R03` Yield 0 Auto-Blocks")
    lines.append("")
    lines.append(
        "Candidate rules `R01-R11` are gated on the Block 4 policy slice using a 95% Wilson lower bound "
        "(`>= 0.80` for hard auto-reject rules, `>= 0.10` for soft boost rules) and `support >= 30`. "
        "All three hard rules (`R01-R03`) failed the statistical gate (`0` auto-blocks in production policy); "
        "only soft rule `R09` passed (`wilson_95_lb = 0.125408`, `+0.05` additive score boost)."
    )
    lines.append("")
    lines.append(
        "| Rule | Tier | Policy Support | Policy Bad | Policy Precision | Wilson 95% LB | Gate Status | Blind Hits | Blind Frauds | Blind Precision | Blind Fraud Amt Proxy |"
    )
    lines.append(
        "| :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |"
    )
    for _, r in result.rule_gate_audit_df.iterrows():
        status = "ENABLED" if r["gate_enabled"] else f"DISABLED ({r['gate_disable_reason']})"
        lines.append(
            f"| `{r['rule_id']}` | {r['tier']} | {int(r['policy_slice_support']):,} | "
            f"{int(r['policy_slice_bad_hits']):,} | {_fmt_pct(r['policy_slice_precision'])} | "
            f"{_fmt_num(r['policy_slice_wilson_95_lb'], 6)} | {status} | "
            f"{int(r['blind_test_hits']):,} | {int(r['blind_test_fraud_hits']):,} | "
            f"{_fmt_pct(r['blind_test_precision'])} | {_fmt_money(r['blind_test_fraud_amt_proxy'])} |"
        )
    lines.append("")

    # Highlight ungated counterfactual on R01-R03
    ungated_row = result.operating_summary_df[
        (result.operating_summary_df["time_scope"] == "ALL_BLIND_5_6")
        & (result.operating_summary_df["capacity_pct"] == 1.0)
        & (result.operating_summary_df["strategy"] == "hard_rules_forced_ungated_r01_r03")
    ]
    if not ungated_row.empty:
        u = ungated_row.iloc[0]
        lines.append(
            f"> **Ungated Counterfactual (`R01-R03` forced without Wilson gate on Block 5-6)**: "
            f"Would auto-block `{int(u['reject_count']):,}` transactions, catching only `{int(u['reject_fraud_count']):,}` frauds "
            f"(`{_fmt_pct(u['precision'])}` precision, `{_fmt_money(u['reject_fraud_amt_proxy'])}` exposure proxy) while falsely blocking "
            f"`{int(u['reject_good_count']):,}` legitimate customers. Keeping `R01-R03` gated at `0` auto-blocks prevents unverified customer harm."
        )
        lines.append("")

    # Section 3: Multi-capacity strategy comparison
    lines.append("## 3. Multi-Capacity Strategy Comparison (Block 5-6 Blind Test)")
    lines.append("")
    lines.append(
        "| Capacity | Strategy | Auto-Blocks | Manual Reviews | Good Customers Frictioned | Frauds Caught | Precision | Recall | Amount Capture | Base Net Value Proxy ($10 rev / $25 fric / 0.55 rec) |"
    )
    lines.append(
        "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    all_op = result.operating_summary_df[result.operating_summary_df["time_scope"] == "ALL_BLIND_5_6"]
    base_sens = result.sensitivity_df[
        (result.sensitivity_df["time_scope"] == "ALL_BLIND_5_6")
        & (result.sensitivity_df["manual_review_cost"] == 10.0)
        & (result.sensitivity_df["false_block_friction_cost"] == 25.0)
        & (result.sensitivity_df["loss_recovery_factor"] == 0.55)
    ].set_index(["capacity_pct", "strategy"])

    for _, row in all_op.iterrows():
        key = (row["capacity_pct"], row["strategy"])
        base_nb = (
            float(base_sens.loc[key, "net_economic_value_proxy"])
            if key in base_sens.index
            else None
        )
        lines.append(
            f"| {row['capacity_pct']:.1f}% | `{row['strategy']}` | {int(row['reject_count']):,} | "
            f"{int(row['review_count']):,} | {int(row['intervened_good_count']):,} | "
            f"{int(row['intervened_fraud_count']):,} | {_fmt_pct(row['precision'])} | "
            f"{_fmt_pct(row['recall'])} | {_fmt_pct(row['captured_amount_share'])} | {_fmt_money(base_nb)} |"
        )
    lines.append("")

    # Section 4: Cost sensitivity & negative-ROI regimes
    lines.append("## 4. Cost-Parameter Sensitivity & Negative-ROI Failure Regimes")
    lines.append("")
    lines.append(
        "Across the 27-cell cost grid (`manual_review_cost` in `{$5, $10, $20}` x "
        "`false_block_friction_cost` in `{$10, $25, $50}` x `loss_recovery_factor` in `{0.35, 0.55, 0.75}`, "
        f"with manual-review friction weight `{result.review_friction_weight:.2f}`), "
        "high review volume at `5.0%` capacity exhibits sharp diminishing returns and frequent negative-ROI regimes:"
    )
    lines.append("")
    lines.append(
        "| Capacity | Strategy | Negative-ROI Cells | Negative-ROI Share | Base Case Net Value | Worst-Case Net Value | Worst-Case Regime | Best-Case Net Value |"
    )
    lines.append(
        "| ---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: |"
    )
    for _, row in result.negative_roi_summary_df.iterrows():
        lines.append(
            f"| {row['capacity_pct']:.1f}% | `{row['strategy']}` | "
            f"{int(row['negative_roi_cells'])}/{int(row['total_cost_cells'])} | "
            f"{_fmt_pct(row['negative_roi_share'], 1)} | "
            f"{_fmt_money(row['base_case_net_value_proxy'])} | "
            f"{_fmt_money(row['worst_net_value_proxy'])} | `{row['worst_regime_params']}` | "
            f"{_fmt_money(row['best_net_value_proxy'])} |"
        )
    lines.append("")

    # Section 5: Time-block stability
    lines.append("## 5. Time-Block Stability (Block 5 vs. Block 6)")
    lines.append("")
    lines.append(
        "| Time Block | Capacity | Strategy | Base Fraud Rate | Precision | Recall | Amount Capture | Cutoff Median | Cutoff P10-P90 | Cutoff Std |"
    )
    lines.append(
        "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |"
    )
    for _, row in result.time_block_stability_df.iterrows():
        p10_p90 = (
            f"{row['daily_cutoff_score_p10']:.4f} - {row['daily_cutoff_score_p90']:.4f}"
            if pd.notna(row["daily_cutoff_score_p10"])
            else "N/A"
        )
        lines.append(
            f"| `{row['time_scope']}` | {row['capacity_pct']:.1f}% | `{row['strategy']}` | "
            f"{_fmt_pct(row['fraud_base_rate'])} | {_fmt_pct(row['precision'])} | "
            f"{_fmt_pct(row['recall'])} | {_fmt_pct(row['captured_amount_share'])} | "
            f"{_fmt_num(row['daily_cutoff_score_median'], 4)} | {p10_p90} | "
            f"{_fmt_num(row['daily_cutoff_score_std'], 4)} |"
        )
    lines.append("")

    # Section 6: Review queue & FP/FN error analysis
    lines.append("## 6. Auditable Risk-Ops Review Queue & FP/FN Error Analysis")
    lines.append("")
    lines.append(
        f"Exported `{len(queue_df)}` unique real blind-test cases at `1.0%` daily review capacity to `{queue_csv_rel}` "
        "with blank Risk-Ops feedback columns (`analyst_verdict`, `confirmed_fraud_flag`, `customer_friction_flag`, `disposition_notes`)."
    )
    lines.append("")
    lines.append(
        "| Case Bucket | Exported Cases | Actual Fraud Count | Actual Legit Count | Median Amount Proxy | Max Amount Proxy | Median Risk Score | R09 Boosted Cases |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for bucket in ("REVIEW_QUEUE_TOP", "AUDIT_FALSE_POSITIVE", "AUDIT_FALSE_NEGATIVE"):
        sub = queue_df[queue_df["case_bucket"] == bucket]
        if sub.empty:
            continue
        n_fraud = int((sub["offline_label_audit_only"] == "FRAUD").sum())
        n_legit = int((sub["offline_label_audit_only"] == "LEGITIMATE").sum())
        n_r09 = int((sub["r09_boost_applied"] > 0).sum())
        lines.append(
            f"| `{bucket}` | {len(sub)} | {n_fraud} | {n_legit} | "
            f"{_fmt_money(float(sub['amount_proxy'].median()))} | "
            f"{_fmt_money(float(sub['amount_proxy'].max()))} | "
            f"{float(sub['risk_score'].median()):.4f} | {n_r09} |"
        )
    lines.append("")

    # Show top 5 FP and top 5 FN examples
    fp_sub = queue_df[queue_df["case_bucket"] == "AUDIT_FALSE_POSITIVE"].head(5)
    if not fp_sub.empty:
        lines.append("### Representative High-Score False Positives (Customer Friction Audit)")
        lines.append("")
        lines.append(
            "| Transaction ID | Block/Day | Amount Proxy | Risk Score | Calibrated PD | Triggered Rules | Recommended Action |"
        )
        lines.append("| ---: | :--- | ---: | ---: | ---: | :--- | :--- |")
        for _, r in fp_sub.iterrows():
            lines.append(
                f"| `{int(r['transaction_id'])}` | B{int(r['block'])}/D{int(r['day'])} | "
                f"{_fmt_money(float(r['amount_proxy']))} | {float(r['risk_score']):.4f} | "
                f"{float(r['calibrated_pd']):.4f} | `{r['triggered_rules']}` | `{r['recommended_action']}` |"
            )
        lines.append("")

    fn_sub = queue_df[queue_df["case_bucket"] == "AUDIT_FALSE_NEGATIVE"].head(5)
    if not fn_sub.empty:
        lines.append("### Representative High-Amount False Negatives (Missed Fraud Exposure Audit)")
        lines.append("")
        lines.append(
            "| Transaction ID | Block/Day | Amount Proxy | Risk Score | Calibrated PD | Triggered Rules | Recommended Action |"
        )
        lines.append("| ---: | :--- | ---: | ---: | ---: | :--- | :--- |")
        for _, r in fn_sub.iterrows():
            lines.append(
                f"| `{int(r['transaction_id'])}` | B{int(r['block'])}/D{int(r['day'])} | "
                f"{_fmt_money(float(r['amount_proxy']))} | {float(r['risk_score']):.4f} | "
                f"{float(r['calibrated_pd']):.4f} | `{r['triggered_rules']}` | `{r['recommended_action']}` |"
            )
        lines.append("")

    return "\n".join(lines)
