"""Out-of-sample Block 5-6 daily fixed-capacity backtest and 24-cell economic sensitivity analysis."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from fraud.policy.rules import compute_dual_engine_arrays, evaluate_rules_matrix

BUDGETS: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05)
ECONOMIC_GRID_H: tuple[float, ...] = (0.5, 0.8, 1.0)
ECONOMIC_GRID_C: tuple[float, ...] = (1.0, 5.0)
ECONOMIC_GRID_W: tuple[float, ...] = (10.0, 50.0)
ECONOMIC_GRID_U: tuple[float, ...] = (0.0, 0.05)


def _safe_ratio(num: float, den: float, reason_if_zero: str) -> tuple[float | None, str | None]:
    if den <= 0:
        return None, reason_if_zero
    return round(float(num / den), 6), None


def compute_net_benefit(
    reject_fraud_amt: float,
    review_fraud_amt: float,
    review_count: int,
    reject_good_count: int,
    review_good_count: int,
    *,
    h: float,
    c: float,
    w: float,
    u: float,
) -> float:
    """Net benefit formula per Section 6:
    reject_fraud_amt + h * review_fraud_amt - c * review_count - w * (reject_good_count + u * review_good_count)
    """
    val = (
        float(reject_fraud_amt)
        + float(h) * float(review_fraud_amt)
        - float(c) * int(review_count)
        - float(w) * (int(reject_good_count) + float(u) * int(review_good_count))
    )
    return round(val, 2)


def _aggregate_counts(
    y: np.ndarray,
    amt: np.ndarray,
    reject_mask: np.ndarray,
    review_mask: np.ndarray,
) -> dict[str, Any]:
    """Compute exact numerators and denominators for reject, review, and combined intervened sets."""
    intervened = reject_mask | review_mask
    is_fraud = y == 1
    is_good = y == 0

    total_tx = int(len(y))
    total_fraud = int(np.sum(is_fraud))
    total_good = int(np.sum(is_good))
    total_fraud_amt = float(np.sum(amt[is_fraud]))

    rej_cnt = int(np.sum(reject_mask))
    rej_fraud_cnt = int(np.sum(reject_mask & is_fraud))
    rej_good_cnt = int(np.sum(reject_mask & is_good))
    rej_fraud_amt = float(np.sum(amt[reject_mask & is_fraud]))

    rev_cnt = int(np.sum(review_mask))
    rev_fraud_cnt = int(np.sum(review_mask & is_fraud))
    rev_good_cnt = int(np.sum(review_mask & is_good))
    rev_fraud_amt = float(np.sum(amt[review_mask & is_fraud]))

    int_cnt = int(np.sum(intervened))
    int_fraud_cnt = int(np.sum(intervened & is_fraud))
    int_good_cnt = int(np.sum(intervened & is_good))
    int_fraud_amt = float(np.sum(amt[intervened & is_fraud]))

    return {
        "total_tx": total_tx,
        "total_fraud": total_fraud,
        "total_good": total_good,
        "total_fraud_amt": round(total_fraud_amt, 2),
        "reject_count": rej_cnt,
        "reject_fraud_count": rej_fraud_cnt,
        "reject_good_count": rej_good_cnt,
        "reject_fraud_amt": round(rej_fraud_amt, 2),
        "review_count": rev_cnt,
        "review_fraud_count": rev_fraud_cnt,
        "review_good_count": rev_good_cnt,
        "review_fraud_amt": round(rev_fraud_amt, 2),
        "intervened_count": int_cnt,
        "intervened_fraud_count": int_fraud_cnt,
        "intervened_good_count": int_good_cnt,
        "intervened_fraud_amt": round(int_fraud_amt, 2),
    }


def _metrics_from_counts(counts: dict[str, Any]) -> dict[str, Any]:
    """Recompute all ratios strictly from summed numerators/denominators; zero denominators yield null + reason."""
    reasons: dict[str, str] = {}

    def _ratio(key: str, num: float, den: float, reason: str) -> float | None:
        val, r = _safe_ratio(num, den, reason)
        if r is not None:
            reasons[key] = r
        return val

    recall = _ratio("recall", counts["intervened_fraud_count"], counts["total_fraud"], "zero_actual_fraud")
    precision = _ratio("precision", counts["intervened_fraud_count"], counts["intervened_count"], "zero_interventions")
    fpr = _ratio("fpr", counts["intervened_good_count"], counts["total_good"], "zero_actual_good")
    captured_amt_share = _ratio(
        "captured_amount_share",
        counts["intervened_fraud_amt"],
        counts["total_fraud_amt"],
        "zero_fraud_amount",
    )
    hard_reject_amt_share = _ratio(
        "hard_reject_amount_share",
        counts["reject_fraud_amt"],
        counts["total_fraud_amt"],
        "zero_fraud_amount",
    )

    reject_precision = _ratio("reject_precision", counts["reject_fraud_count"], counts["reject_count"], "zero_hard_rejects")
    reject_recall = _ratio("reject_recall", counts["reject_fraud_count"], counts["total_fraud"], "zero_actual_fraud")
    review_precision = _ratio("review_precision", counts["review_fraud_count"], counts["review_count"], "zero_reviews")
    review_recall = _ratio("review_recall", counts["review_fraud_count"], counts["total_fraud"], "zero_actual_fraud")

    return {
        **counts,
        "recall": recall,
        "precision": precision,
        "fpr": fpr,
        "captured_amount_share": captured_amt_share,
        "hard_reject_amount_share": hard_reject_amt_share,
        "reject_precision": reject_precision,
        "reject_recall": reject_recall,
        "review_precision": review_precision,
        "review_recall": review_recall,
        "null_reasons": reasons,
    }


def _sum_count_dicts(items: list[dict[str, Any]]) -> dict[str, Any]:
    sum_keys = (
        "total_tx",
        "total_fraud",
        "total_good",
        "total_fraud_amt",
        "reject_count",
        "reject_fraud_count",
        "reject_good_count",
        "reject_fraud_amt",
        "review_count",
        "review_fraud_count",
        "review_good_count",
        "review_fraud_amt",
        "intervened_count",
        "intervened_fraud_count",
        "intervened_good_count",
        "intervened_fraud_amt",
    )
    agg: dict[str, Any] = {}
    for k in sum_keys:
        if k.endswith("_amt"):
            agg[k] = round(sum(float(d[k]) for d in items), 2)
        else:
            agg[k] = int(sum(int(d[k]) for d in items))
    return agg


def _select_top_k_indices(
    candidate_indices: np.ndarray,
    scores: np.ndarray,
    ts: np.ndarray,
    tx_id: np.ndarray,
    k: int,
) -> np.ndarray:
    if k <= 0 or len(candidate_indices) == 0:
        return np.empty(0, dtype=np.int64)
    # Sort by score descending, event_ts ascending, transaction_id ascending
    sub_scores = scores[candidate_indices]
    sub_ts = ts[candidate_indices]
    sub_tx = tx_id[candidate_indices]
    order = np.lexsort((sub_tx, sub_ts, -sub_scores))
    chosen = order[: min(k, len(order))]
    return candidate_indices[chosen]


def run_fixed_capacity_backtest(
    blind_df: pd.DataFrame,
    blind_features_df: pd.DataFrame,
    blind_calibrated_pd: np.ndarray,
    policy_config: dict[str, Any],
    *,
    budgets: tuple[float, ...] = BUDGETS,
) -> dict[str, Any]:
    """Run independent daily fixed-capacity backtest on Block 5-6 across 3 engines and 4 budgets."""
    n = len(blind_df)
    if n == 0:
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
    H, S, q = compute_dual_engine_arrays(pd_cal, hits_map, enabled_hard, enabled_soft)
    tau = float(policy_config["tau"])

    unique_days = sorted(int(d) for d in np.unique(days))
    day_to_indices: dict[int, np.ndarray] = {d: np.flatnonzero(days == d) for d in unique_days}
    day_to_block: dict[int, int] = {d: int(blocks[day_to_indices[d][0]]) for d in unique_days}

    engines = ("rules_only", "model_only", "dual_engine")
    daily_records: list[dict[str, Any]] = []
    by_engine_budget: list[dict[str, Any]] = []
    by_block: list[dict[str, Any]] = []
    economic_grid: list[dict[str, Any]] = []

    # Online threshold (fixed tau) evaluation for dual_engine
    online_rej = H > 0
    online_rev = (~online_rej) & (q >= tau)
    online_full_metrics = _metrics_from_counts(_aggregate_counts(y, amt, online_rej, online_rev))

    online_vs_budgets: list[dict[str, Any]] = []
    for b in budgets:
        over_cap_days = 0
        unused_cap_total = 0
        total_cap = 0
        for d in unique_days:
            idx = day_to_indices[d]
            k = math.floor(b * len(idx))
            total_cap += k
            rev_d = int(np.sum(online_rev[idx]))
            if rev_d > k:
                over_cap_days += 1
            else:
                unused_cap_total += k - rev_d
        online_vs_budgets.append(
            {
                "budget": b,
                "total_capacity": total_cap,
                "online_reviews": int(np.sum(online_rev)),
                "unused_capacity": unused_cap_total,
                "over_capacity_days": over_cap_days,
                "total_days": len(unique_days),
            }
        )

    # Fixed-capacity daily simulation for every budget & engine
    summary_lookup: dict[tuple[float, str], dict[str, Any]] = {}

    for b in budgets:
        for eng in engines:
            per_day_counts: list[dict[str, Any]] = []
            block_buckets: dict[int, list[dict[str, Any]]] = {}
            zero_cap_days = 0
            total_capacity = 0
            unused_capacity = 0

            for d in unique_days:
                idx = day_to_indices[d]
                day_n = len(idx)
                k = math.floor(b * day_n)
                total_capacity += k
                if k == 0:
                    zero_cap_days += 1

                rej_local = np.zeros(day_n, dtype=bool)
                rev_local = np.zeros(day_n, dtype=bool)

                if eng == "rules_only":
                    rej_local = H[idx] > 0
                    cand_pos = np.flatnonzero((~rej_local) & (S[idx] > 0))
                    chosen = _select_top_k_indices(
                        cand_pos,
                        S[idx].astype(np.float64),
                        ts[idx],
                        tx_id[idx],
                        k,
                    )
                    rev_local[chosen] = True
                elif eng == "model_only":
                    cand_pos = np.arange(day_n, dtype=np.int64)
                    chosen = _select_top_k_indices(cand_pos, pd_cal[idx], ts[idx], tx_id[idx], k)
                    rev_local[chosen] = True
                elif eng == "dual_engine":
                    rej_local = H[idx] > 0
                    cand_pos = np.flatnonzero(~rej_local)
                    chosen = _select_top_k_indices(cand_pos, q[idx], ts[idx], tx_id[idx], k)
                    rev_local[chosen] = True

                rev_used = int(np.sum(rev_local))
                unused_capacity += max(0, k - rev_used)

                c_day = _aggregate_counts(y[idx], amt[idx], rej_local, rev_local)
                per_day_counts.append(c_day)
                blk = day_to_block[d]
                block_buckets.setdefault(blk, []).append(c_day)

                daily_records.append(
                    {
                        "day": d,
                        "block": blk,
                        "budget": b,
                        "engine": eng,
                        "capacity_k": k,
                        "unused_capacity": max(0, k - rev_used),
                        **_metrics_from_counts(c_day),
                    }
                )

            full_counts = _sum_count_dicts(per_day_counts)
            full_metrics = _metrics_from_counts(full_counts)
            # Default representative economic scenario (h=0.8, c=5, w=50, u=0.05)
            rep_nb = compute_net_benefit(
                full_metrics["reject_fraud_amt"],
                full_metrics["review_fraud_amt"],
                full_metrics["review_count"],
                full_metrics["reject_good_count"],
                full_metrics["review_good_count"],
                h=0.8,
                c=5.0,
                w=50.0,
                u=0.05,
            )
            row_summary = {
                "budget": b,
                "engine": eng,
                "total_days": len(unique_days),
                "zero_capacity_days": zero_cap_days,
                "total_capacity": total_capacity,
                "unused_capacity": unused_capacity,
                "hard_reject_verified": bool(policy_config.get("hard_reject_verified", False)),
                "representative_net_benefit": rep_nb,
                **full_metrics,
            }
            by_engine_budget.append(row_summary)
            summary_lookup[(b, eng)] = row_summary

            for blk in sorted(block_buckets.keys()):
                blk_counts = _sum_count_dicts(block_buckets[blk])
                by_block.append(
                    {
                        "block": blk,
                        "budget": b,
                        "engine": eng,
                        **_metrics_from_counts(blk_counts),
                    }
                )

        # 24-cell economic sensitivity grid for this budget
        for h in ECONOMIC_GRID_H:
            for c in ECONOMIC_GRID_C:
                for w in ECONOMIC_GRID_W:
                    for u in ECONOMIC_GRID_U:
                        nb_map = {}
                        for eng in engines:
                            m = summary_lookup[(b, eng)]
                            nb_map[eng] = compute_net_benefit(
                                m["reject_fraud_amt"],
                                m["review_fraud_amt"],
                                m["review_count"],
                                m["reject_good_count"],
                                m["review_good_count"],
                                h=h,
                                c=c,
                                w=w,
                                u=u,
                            )
                        economic_grid.append(
                            {
                                "budget": b,
                                "h": h,
                                "c": c,
                                "w": w,
                                "u": u,
                                "rules_only_net_benefit": nb_map["rules_only"],
                                "model_only_net_benefit": nb_map["model_only"],
                                "dual_engine_net_benefit": nb_map["dual_engine"],
                                "delta_vs_rules_only": round(
                                    nb_map["dual_engine"] - nb_map["rules_only"], 2
                                ),
                                "delta_vs_model_only": round(
                                    nb_map["dual_engine"] - nb_map["model_only"], 2
                                ),
                            }
                        )

    return {
        "budgets": list(budgets),
        "total_days": len(unique_days),
        "hard_reject_verified": bool(policy_config.get("hard_reject_verified", False)),
        "by_engine_budget": by_engine_budget,
        "by_block": by_block,
        "online_threshold_summary": {
            "tau": tau,
            "metrics": online_full_metrics,
            "vs_daily_budgets": online_vs_budgets,
        },
        "economic_sensitivity_grid": economic_grid,
        "daily_table": daily_records,
    }
