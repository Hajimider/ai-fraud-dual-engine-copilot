"""Candidate rules R01-R11, nearest-rank quantile fitting, Wilson 95% gating, and dual-engine decisioning."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from fraud.config import sha256_json

WILSON_Z_95 = 1.959963984540054
MIN_RULE_SUPPORT = 30
HARD_WILSON_MIN = 0.80
SOFT_WILSON_MIN = 0.10
PREDICATE_VERSION = "v1.0"


class PolicyPublishError(ValueError):
    """Raised when a policy cannot be safely published (e.g., empty non-hard-reject calibration slice)."""


RULE_DEFINITIONS: tuple[dict[str, str], ...] = (
    {
        "rule_id": "R01",
        "tier": "hard",
        "predicate_version": PREDICATE_VERSION,
        "expression": "C.m>=10 AND C.r>=0.25 AND C.n1>=5",
        "description": "卡号近30日成熟笔数>=10且成熟欺诈率>=25%且近1日高频>=5",
    },
    {
        "rule_id": "R02",
        "tier": "hard",
        "predicate_version": PREDICATE_VERSION,
        "expression": "D.m>=10 AND D.r>=0.25 AND D.n1>=8",
        "description": "设备近30日成熟笔数>=10且成熟欺诈率>=25%且近1日高频>=8",
    },
    {
        "rule_id": "R03",
        "tier": "hard",
        "predicate_version": PREDICATE_VERSION,
        "expression": "C.m>=5 AND D.m>=5 AND C.r>=0.15 AND D.r>=0.15 AND amt>=Q0.95(amt)",
        "description": "卡号与设备成熟欺诈率双高(>=15%)且当前交易金额>=95分位",
    },
    {
        "rule_id": "R04",
        "tier": "soft",
        "predicate_version": PREDICATE_VERSION,
        "expression": "C.n1>=max(3, Q0.99(C.n1))",
        "description": "卡号近1日频次异常冲高(>=max(3, Q0.99))",
    },
    {
        "rule_id": "R05",
        "tier": "soft",
        "predicate_version": PREDICATE_VERSION,
        "expression": "D.n7>=max(5, Q0.99(D.n7))",
        "description": "设备近7日频次异常冲高(>=max(5, Q0.99))",
    },
    {
        "rule_id": "R06",
        "tier": "soft",
        "predicate_version": PREDICATE_VERSION,
        "expression": "A.n1>=max(5, Q0.995(A.n1)) AND C.z7>=2",
        "description": "地址近1日高频聚集且卡号金额相对近7日偏离z7>=2",
    },
    {
        "rule_id": "R07",
        "tier": "soft",
        "predicate_version": PREDICATE_VERSION,
        "expression": "E.n1>=Q0.99(E.n1) AND E.m>=20 AND E.r>=0.08",
        "description": "邮箱域近1日高频且30日成熟样本>=20、成熟欺诈率>=8%",
    },
    {
        "rule_id": "R08",
        "tier": "soft",
        "predicate_version": PREDICATE_VERSION,
        "expression": "C.n7>=5 AND C.z7>=3",
        "description": "卡号近7日活跃(>=5笔)且当前金额严重偏离历史(z7>=3)",
    },
    {
        "rule_id": "R09",
        "tier": "soft",
        "predicate_version": PREDICATE_VERSION,
        "expression": "D.n7>=5 AND D.z7>=3",
        "description": "设备近7日活跃(>=5笔)且当前金额严重偏离历史(z7>=3)",
    },
    {
        "rule_id": "R10",
        "tier": "soft",
        "predicate_version": PREDICATE_VERSION,
        "expression": "A.m>=20 AND A.r>=0.10 AND amt>=Q0.90(amt)",
        "description": "高风险地址(成熟>=20且欺诈率>=10%)叠加高额交易(>=90分位)",
    },
    {
        "rule_id": "R11",
        "tier": "soft",
        "predicate_version": PREDICATE_VERSION,
        "expression": "E.m>=20 AND E.r>=0.08 AND C.n7==0 AND amt>=Q0.95(amt)",
        "description": "高风险邮箱域叠加冷启动卡号(7日0笔)及超大额交易(>=95分位)",
    },
)

RULE_ID_TO_META: dict[str, dict[str, str]] = {r["rule_id"]: r for r in RULE_DEFINITIONS}
HARD_RULE_IDS: tuple[str, ...] = tuple(r["rule_id"] for r in RULE_DEFINITIONS if r["tier"] == "hard")
SOFT_RULE_IDS: tuple[str, ...] = tuple(r["rule_id"] for r in RULE_DEFINITIONS if r["tier"] == "soft")


def nearest_rank_quantile(values: np.ndarray, p: float) -> float:
    """Compute exact nearest-rank quantile for p in (0, 1]."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        raise ValueError("Cannot compute nearest-rank quantile on empty array")
    if not (0.0 < p <= 1.0):
        raise ValueError(f"Quantile p must be in (0, 1], got {p}")
    sorted_arr = np.sort(arr)
    idx = max(0, min(n - 1, math.ceil(p * n) - 1))
    return float(sorted_arr[idx])


def wilson_lower_bound(bad_hits: int, support: int, z: float = WILSON_Z_95) -> float:
    """Two-sided 95% Wilson score interval lower bound for binomial proportion."""
    if support <= 0:
        return 0.0
    p = bad_hits / support
    z2 = z * z
    denom = 1.0 + z2 / support
    center = (p + z2 / (2.0 * support)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * support)) / support)) / denom
    return max(0.0, center - half)


def compute_training_quantiles(train_features_df: pd.DataFrame) -> dict[str, float]:
    """Compute frozen nearest-rank quantiles Qp(X) on Block 0-3 valid training rows."""
    amt_valid = train_features_df["transaction_amt"].to_numpy(dtype=np.float64)
    c_valid = train_features_df["card_missing"].to_numpy(dtype=np.float64) < 0.5
    d_valid = train_features_df["device_missing"].to_numpy(dtype=np.float64) < 0.5
    a_valid = train_features_df["addr_missing"].to_numpy(dtype=np.float64) < 0.5
    e_valid = train_features_df["email_missing"].to_numpy(dtype=np.float64) < 0.5

    def _safe_q(col: str, mask: np.ndarray, p: float, fallback: float) -> float:
        vals = train_features_df.loc[mask, col].to_numpy(dtype=np.float64)
        return nearest_rank_quantile(vals, p) if len(vals) > 0 else fallback

    return {
        "q90_amt": round(nearest_rank_quantile(amt_valid, 0.90), 6),
        "q95_amt": round(nearest_rank_quantile(amt_valid, 0.95), 6),
        "q99_c_n1": round(_safe_q("card_n1", c_valid, 0.99, 3.0), 6),
        "q99_d_n7": round(_safe_q("device_n7", d_valid, 0.99, 5.0), 6),
        "q995_a_n1": round(_safe_q("addr_n1", a_valid, 0.995, 5.0), 6),
        "q99_e_n1": round(_safe_q("email_n1", e_valid, 0.99, 1.0), 6),
    }


def evaluate_rules_matrix(
    features_df: pd.DataFrame,
    quantiles: dict[str, float],
) -> dict[str, np.ndarray]:
    """Vectorized evaluation of all 11 candidate rules R01-R11 with strict missing/invalid guards."""
    amt = features_df["transaction_amt"].to_numpy(dtype=np.float64)
    amt_ok = np.isfinite(amt) & (amt >= 0.0)

    c_ok = features_df["card_missing"].to_numpy(dtype=np.float64) < 0.5
    e_ok = features_df["email_missing"].to_numpy(dtype=np.float64) < 0.5
    d_ok = features_df["device_missing"].to_numpy(dtype=np.float64) < 0.5
    a_ok = features_df["addr_missing"].to_numpy(dtype=np.float64) < 0.5

    c_n1 = features_df["card_n1"].to_numpy(dtype=np.float64)
    c_n7 = features_df["card_n7"].to_numpy(dtype=np.float64)
    c_z7 = features_df["card_z7"].to_numpy(dtype=np.float64)
    c_z7_ok = c_ok & (features_df["card_z7_valid"].to_numpy(dtype=np.float64) >= 0.5) & np.isfinite(c_z7)
    c_m = features_df["card_mature_n"].to_numpy(dtype=np.float64)
    c_r = features_df["card_mature_rate"].to_numpy(dtype=np.float64)

    e_n1 = features_df["email_n1"].to_numpy(dtype=np.float64)
    e_m = features_df["email_mature_n"].to_numpy(dtype=np.float64)
    e_r = features_df["email_mature_rate"].to_numpy(dtype=np.float64)

    d_n1 = features_df["device_n1"].to_numpy(dtype=np.float64)
    d_n7 = features_df["device_n7"].to_numpy(dtype=np.float64)
    d_z7 = features_df["device_z7"].to_numpy(dtype=np.float64)
    d_z7_ok = d_ok & (features_df["device_z7_valid"].to_numpy(dtype=np.float64) >= 0.5) & np.isfinite(d_z7)
    d_m = features_df["device_mature_n"].to_numpy(dtype=np.float64)
    d_r = features_df["device_mature_rate"].to_numpy(dtype=np.float64)

    a_n1 = features_df["addr_n1"].to_numpy(dtype=np.float64)
    a_m = features_df["addr_mature_n"].to_numpy(dtype=np.float64)
    a_r = features_df["addr_mature_rate"].to_numpy(dtype=np.float64)

    r04_thr = max(3.0, float(quantiles["q99_c_n1"]))
    r05_thr = max(5.0, float(quantiles["q99_d_n7"]))
    r06_thr = max(5.0, float(quantiles["q995_a_n1"]))
    r07_thr = float(quantiles["q99_e_n1"])
    q90_amt = float(quantiles["q90_amt"])
    q95_amt = float(quantiles["q95_amt"])

    return {
        "R01": c_ok & (c_m >= 10) & (c_r >= 0.25) & (c_n1 >= 5),
        "R02": d_ok & (d_m >= 10) & (d_r >= 0.25) & (d_n1 >= 8),
        "R03": c_ok & d_ok & amt_ok & (c_m >= 5) & (d_m >= 5) & (c_r >= 0.15) & (d_r >= 0.15) & (amt >= q95_amt),
        "R04": c_ok & (c_n1 >= r04_thr),
        "R05": d_ok & (d_n7 >= r05_thr),
        "R06": a_ok & c_z7_ok & (a_n1 >= r06_thr) & (c_z7 >= 2.0),
        "R07": e_ok & (e_n1 >= r07_thr) & (e_m >= 20) & (e_r >= 0.08),
        "R08": c_z7_ok & (c_n7 >= 5) & (c_z7 >= 3.0),
        "R09": d_z7_ok & (d_n7 >= 5) & (d_z7 >= 3.0),
        "R10": a_ok & amt_ok & (a_m >= 20) & (a_r >= 0.10) & (amt >= q90_amt),
        "R11": e_ok & c_ok & amt_ok & (e_m >= 20) & (e_r >= 0.08) & (c_n7 == 0) & (amt >= q95_amt),
    }


def compute_dual_engine_arrays(
    calibrated_pd: np.ndarray,
    rule_hits: dict[str, np.ndarray],
    enabled_hard: list[str],
    enabled_soft: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (H_counts, S_counts, q_scores) arrays."""
    n = len(calibrated_pd)
    H = np.zeros(n, dtype=np.int32)
    S = np.zeros(n, dtype=np.int32)
    for rid in enabled_hard:
        H += rule_hits[rid].astype(np.int32)
    for rid in enabled_soft:
        S += rule_hits[rid].astype(np.int32)
    q = np.minimum(1.0, np.asarray(calibrated_pd, dtype=np.float64) + 0.05 * np.minimum(S, 3))
    return H, S, q


def compile_and_gate_policy(
    train_features_df: pd.DataFrame,
    policy_features_df: pd.DataFrame,
    policy_y: np.ndarray,
    policy_calibrated_pd: np.ndarray,
    *,
    mode: str = "demo",
    forced_enabled_rules: list[str] | None = None,
    is_fixture: bool = False,
) -> dict[str, Any]:
    """Fit Block 0-3 quantiles, evaluate R01-R11 on Block 4 policy slice with Wilson 95% gate, and freeze tau."""
    quantiles = compute_training_quantiles(train_features_df)
    hits_policy = evaluate_rules_matrix(policy_features_df, quantiles)
    y = np.asarray(policy_y, dtype=np.int64)
    total_bad = int(np.sum(y == 1))

    rule_stats: list[dict[str, Any]] = []
    enabled_hard: list[str] = []
    enabled_soft: list[str] = []
    cumulative_bad_mask = np.zeros(len(y), dtype=bool)

    for meta in RULE_DEFINITIONS:
        rid = meta["rule_id"]
        tier = meta["tier"]
        mask = hits_policy[rid]
        support = int(np.sum(mask))
        bad_hits = int(np.sum(y[mask] == 1)) if support > 0 else 0
        precision = round(bad_hits / support, 6) if support > 0 else None
        lb = round(wilson_lower_bound(bad_hits, support), 6) if support > 0 else 0.0

        min_lb = HARD_WILSON_MIN if tier == "hard" else SOFT_WILSON_MIN
        if forced_enabled_rules is not None:
            enabled = rid in forced_enabled_rules
            disable_reason = None if enabled else "disabled_by_fixture"
        else:
            if support < MIN_RULE_SUPPORT:
                enabled = False
                disable_reason = f"support<{MIN_RULE_SUPPORT} ({support})"
            elif lb < min_lb:
                enabled = False
                disable_reason = f"wilson_lb<{min_lb:.2f} ({lb:.4f})"
            else:
                enabled = True
                disable_reason = None

        inc_bad_mask = mask & (y == 1) & (~cumulative_bad_mask)
        inc_bad = int(np.sum(inc_bad_mask))
        inc_cov = round(inc_bad / total_bad, 6) if total_bad > 0 else None
        if enabled:
            cumulative_bad_mask |= mask & (y == 1)
            if tier == "hard":
                enabled_hard.append(rid)
            else:
                enabled_soft.append(rid)

        rule_stats.append(
            {
                "rule_id": rid,
                "tier": tier,
                "predicate_version": meta["predicate_version"],
                "expression": meta["expression"],
                "description": meta["description"],
                "support": support,
                "bad_hits": bad_hits,
                "precision": precision,
                "wilson_95_lb": lb,
                "incremental_bad_hits": inc_bad,
                "incremental_coverage": inc_cov,
                "enabled": enabled,
                "disable_reason": disable_reason,
            }
        )

    H, S, q = compute_dual_engine_arrays(policy_calibrated_pd, hits_policy, enabled_hard, enabled_soft)
    non_hard_mask = H == 0
    non_hard_count = int(np.sum(non_hard_mask))
    if non_hard_count == 0:
        raise PolicyPublishError(
            "All policy-slice transactions were hard-rejected; cannot compute tau on empty non-hard set."
        )

    q_non_hard = q[non_hard_mask]
    tau = nearest_rank_quantile(q_non_hard, 0.99)
    actual_review_count = int(np.sum(q_non_hard >= tau))
    actual_review_rate = round(actual_review_count / len(y), 6) if len(y) > 0 else 0.0
    non_hard_review_rate = round(actual_review_count / non_hard_count, 6)

    hard_reject_verified = len(enabled_hard) > 0
    policy_core = {
        "mode": mode,
        "is_fixture": is_fixture,
        "predicate_version": PREDICATE_VERSION,
        "quantiles": quantiles,
        "enabled_hard_rules": enabled_hard,
        "enabled_soft_rules": enabled_soft,
        "hard_reject_verified": hard_reject_verified,
        "tau": round(float(tau), 8),
        "tau_quantile": 0.99,
        "policy_slice_summary": {
            "row_count": int(len(y)),
            "bad_count": total_bad,
            "hard_reject_count": int(np.sum(H > 0)),
            "non_hard_count": non_hard_count,
            "review_count_at_tau": actual_review_count,
            "actual_review_rate_all": actual_review_rate,
            "actual_review_rate_non_hard": non_hard_review_rate,
        },
        "rules": rule_stats,
    }
    policy_hash = sha256_json(policy_core)[:12]
    prefix = "fixture" if is_fixture else mode
    policy_core["policy_version"] = f"pol-{prefix}-{PREDICATE_VERSION}-{policy_hash}"
    return policy_core


@dataclass
class RuleEvaluationResult:
    action: str
    rules_hit: list[str]
    hard_hits: list[str]
    soft_hits: list[str]
    q_score: float
    tau: float
    triggered_details: list[dict[str, Any]]


def evaluate_single_policy(
    feature_dict: dict[str, float],
    calibrated_pd: float,
    policy_config: dict[str, Any],
) -> RuleEvaluationResult:
    """Fast pure-Python single-transaction evaluation of enabled R01-R11 rules and dual-engine decision."""
    q_map = policy_config["quantiles"]
    amt = float(feature_dict["transaction_amt"])
    amt_ok = math.isfinite(amt) and amt >= 0.0

    c_ok = feature_dict["card_missing"] < 0.5
    e_ok = feature_dict["email_missing"] < 0.5
    d_ok = feature_dict["device_missing"] < 0.5
    a_ok = feature_dict["addr_missing"] < 0.5

    c_n1 = feature_dict["card_n1"]
    c_n7 = feature_dict["card_n7"]
    c_z7 = feature_dict["card_z7"]
    c_z7_ok = c_ok and (feature_dict["card_z7_valid"] >= 0.5) and math.isfinite(c_z7)
    c_m = feature_dict["card_mature_n"]
    c_r = feature_dict["card_mature_rate"]

    e_n1 = feature_dict["email_n1"]
    e_m = feature_dict["email_mature_n"]
    e_r = feature_dict["email_mature_rate"]

    d_n1 = feature_dict["device_n1"]
    d_n7 = feature_dict["device_n7"]
    d_z7 = feature_dict["device_z7"]
    d_z7_ok = d_ok and (feature_dict["device_z7_valid"] >= 0.5) and math.isfinite(d_z7)
    d_m = feature_dict["device_mature_n"]
    d_r = feature_dict["device_mature_rate"]

    a_n1 = feature_dict["addr_n1"]
    a_m = feature_dict["addr_mature_n"]
    a_r = feature_dict["addr_mature_rate"]

    hits = {
        "R01": c_ok and c_m >= 10 and c_r >= 0.25 and c_n1 >= 5,
        "R02": d_ok and d_m >= 10 and d_r >= 0.25 and d_n1 >= 8,
        "R03": c_ok and d_ok and amt_ok and c_m >= 5 and d_m >= 5 and c_r >= 0.15 and d_r >= 0.15 and amt >= float(q_map["q95_amt"]),
        "R04": c_ok and c_n1 >= max(3.0, float(q_map["q99_c_n1"])),
        "R05": d_ok and d_n7 >= max(5.0, float(q_map["q99_d_n7"])),
        "R06": a_ok and c_z7_ok and a_n1 >= max(5.0, float(q_map["q995_a_n1"])) and c_z7 >= 2.0,
        "R07": e_ok and e_n1 >= float(q_map["q99_e_n1"]) and e_m >= 20 and e_r >= 0.08,
        "R08": c_z7_ok and c_n7 >= 5 and c_z7 >= 3.0,
        "R09": d_z7_ok and d_n7 >= 5 and d_z7 >= 3.0,
        "R10": a_ok and amt_ok and a_m >= 20 and a_r >= 0.10 and amt >= float(q_map["q90_amt"]),
        "R11": e_ok and c_ok and amt_ok and e_m >= 20 and e_r >= 0.08 and c_n7 == 0 and amt >= float(q_map["q95_amt"]),
    }

    enabled_hard = set(policy_config.get("enabled_hard_rules", []))
    enabled_soft = set(policy_config.get("enabled_soft_rules", []))

    hard_hits = sorted(rid for rid in HARD_RULE_IDS if rid in enabled_hard and hits[rid])
    soft_hits = sorted(rid for rid in SOFT_RULE_IDS if rid in enabled_soft and hits[rid])
    rules_hit = sorted(hard_hits + soft_hits)

    h_cnt = len(hard_hits)
    s_cnt = len(soft_hits)
    q_score = min(1.0, float(calibrated_pd) + 0.05 * min(s_cnt, 3))
    tau = float(policy_config["tau"])

    if h_cnt > 0:
        action = "REJECT"
    elif q_score >= tau:
        action = "REVIEW"
    else:
        action = "APPROVE"

    triggered_details = [
        {
            "rule_id": rid,
            "tier": RULE_ID_TO_META[rid]["tier"],
            "expression": RULE_ID_TO_META[rid]["expression"],
            "description": RULE_ID_TO_META[rid]["description"],
        }
        for rid in rules_hit
    ]

    return RuleEvaluationResult(
        action=action,
        rules_hit=rules_hit,
        hard_hits=hard_hits,
        soft_hits=soft_hits,
        q_score=round(q_score, 6),
        tau=round(tau, 8),
        triggered_details=triggered_details,
    )
