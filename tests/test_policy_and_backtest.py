"""Exhaustive tests for R01-R11 predicates, Wilson gating, dual-engine priority, daily capacity & net benefit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraud.features.replay import FEATURE_COLUMNS
from fraud.policy.backtest import compute_net_benefit, run_fixed_capacity_backtest
from fraud.policy.rules import (
    PolicyPublishError,
    compile_and_gate_policy,
    evaluate_rules_matrix,
    evaluate_single_policy,
    nearest_rank_quantile,
    wilson_lower_bound,
)


def _base_feature_row(**overrides: float) -> dict[str, float]:
    row = {col: 0.0 for col in FEATURE_COLUMNS}
    row["transaction_amt"] = 50.0
    row["card_mature_rate"] = 0.03
    row["email_mature_rate"] = 0.03
    row["device_mature_rate"] = 0.03
    row["addr_mature_rate"] = 0.03
    row.update(overrides)
    return row


def test_all_11_rules_positive_and_missing_guards() -> None:
    """Every rule R01-R11 must fire on valid true inputs and NEVER fire on missing/invalid inputs."""
    quantiles = {
        "q90_amt": 200.0,
        "q95_amt": 500.0,
        "q99_c_n1": 4.0,
        "q99_d_n7": 6.0,
        "q995_a_n1": 7.0,
        "q99_e_n1": 5.0,
    }

    cases: list[tuple[str, dict[str, float], dict[str, float]]] = [
        ("R01", {"card_mature_n": 10, "card_mature_rate": 0.25, "card_n1": 5}, {"card_missing": 1}),
        ("R02", {"device_mature_n": 10, "device_mature_rate": 0.25, "device_n1": 8}, {"device_missing": 1}),
        (
            "R03",
            {
                "card_mature_n": 5,
                "device_mature_n": 5,
                "card_mature_rate": 0.15,
                "device_mature_rate": 0.15,
                "transaction_amt": 500.0,
            },
            {"device_missing": 1},
        ),
        ("R04", {"card_n1": 4}, {"card_missing": 1}),
        ("R05", {"device_n7": 6}, {"device_missing": 1}),
        ("R06", {"addr_n1": 7, "card_z7": 2.0, "card_z7_valid": 1}, {"card_z7_valid": 0}),
        ("R07", {"email_n1": 5, "email_mature_n": 20, "email_mature_rate": 0.08}, {"email_missing": 1}),
        ("R08", {"card_n7": 5, "card_z7": 3.0, "card_z7_valid": 1}, {"card_z7_valid": 0}),
        ("R09", {"device_n7": 5, "device_z7": 3.0, "device_z7_valid": 1}, {"device_z7_valid": 0}),
        ("R10", {"addr_mature_n": 20, "addr_mature_rate": 0.10, "transaction_amt": 200.0}, {"addr_missing": 1}),
        (
            "R11",
            {
                "email_mature_n": 20,
                "email_mature_rate": 0.08,
                "card_n7": 0,
                "transaction_amt": 500.0,
            },
            {"card_missing": 1},
        ),
    ]

    for rule_id, pos_override, guard_override in cases:
        df_pos = pd.DataFrame([_base_feature_row(**pos_override)])
        hits_pos = evaluate_rules_matrix(df_pos, quantiles)
        assert bool(hits_pos[rule_id][0]) is True, f"{rule_id} failed to trigger on positive case"

        merged_guard = {**pos_override, **guard_override}
        df_guard = pd.DataFrame([_base_feature_row(**merged_guard)])
        hits_guard = evaluate_rules_matrix(df_guard, quantiles)
        assert bool(hits_guard[rule_id][0]) is False, f"{rule_id} erroneously triggered with missing/invalid input"


def test_wilson_gating_and_hard_rule_priority() -> None:
    # Support 40, bad 39 -> LB > 0.80 (pass hard gate); support 20 -> fail support<30 gate
    assert wilson_lower_bound(39, 40) >= 0.80
    assert wilson_lower_bound(25, 40) < 0.80
    assert wilson_lower_bound(10, 40) >= 0.10
    assert nearest_rank_quantile(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), 0.95) == 5.0

    # Construct synthetic policy slice: 40 rows trigger R01 with 39/40 fraud; 100 clean rows
    rows = []
    y = []
    pds = []
    for i in range(40):
        rows.append(_base_feature_row(card_mature_n=12, card_mature_rate=0.35, card_n1=6, transaction_amt=100.0))
        y.append(1 if i < 39 else 0)
        pds.append(0.10)  # Even with low PD, hard rule R01 must reject!
    for i in range(100):
        rows.append(_base_feature_row(card_n1=1, transaction_amt=50.0 + i))
        y.append(0)
        pds.append(0.01 + 0.002 * i)

    df_pol = pd.DataFrame(rows)
    pol = compile_and_gate_policy(
        df_pol,
        df_pol,
        np.array(y),
        np.array(pds),
        mode="demo",
    )
    assert "R01" in pol["enabled_hard_rules"]
    assert pol["hard_reject_verified"] is True

    # Single transaction triggering R01 with very low PD must still be REJECT
    res_hard = evaluate_single_policy(rows[0], calibrated_pd=0.01, policy_config=pol)
    assert res_hard.action == "REJECT"
    assert "R01" in res_hard.rules_hit

    # Soft boost capped at 3 soft rules (+0.15 max), q == tau -> REVIEW
    pol_soft = dict(pol)
    pol_soft["enabled_hard_rules"] = []
    pol_soft["enabled_soft_rules"] = ["R04", "R05", "R08", "R09"]
    pol_soft["tau"] = 0.25
    row_4soft = _base_feature_row(
        card_n1=20,
        card_n7=10,
        card_z7=4.0,
        card_z7_valid=1,
        device_n7=10,
        device_z7=4.0,
        device_z7_valid=1,
    )
    res_soft = evaluate_single_policy(row_4soft, calibrated_pd=0.10, policy_config=pol_soft)
    assert pytest.approx(res_soft.q_score) == 0.25  # 0.10 + 0.05 * min(4, 3) = 0.25 == tau
    assert res_soft.action == "REVIEW"
    assert len(res_soft.soft_hits) == 4


def test_empty_non_hard_policy_refuses_publish() -> None:
    rows = [_base_feature_row(card_mature_n=12, card_mature_rate=0.40, card_n1=6) for _ in range(35)]
    df_pol = pd.DataFrame(rows)
    with pytest.raises(PolicyPublishError):
        compile_and_gate_policy(
            df_pol,
            df_pol,
            np.ones(35, dtype=np.int64),
            np.full(35, 0.5),
            mode="demo",
            forced_enabled_rules=["R01"],
            is_fixture=True,
        )


def test_daily_fixed_capacity_backtest_and_hand_calculated_net_benefit() -> None:
    """Verify exact K=floor(b*N), hard rejects not consuming K, zero-capacity days, zero denominators, and net benefit."""
    # Day 130: 100 tx (at 1% budget K=1; 2 hard rejects -> dual_engine intervenes at most 3)
    # Day 131: 10 tx (at 1% budget K=0 -> zero-capacity day, 0 reviews!)
    n_d1 = 100
    n_d2 = 10
    n = n_d1 + n_d2

    blind_df = pd.DataFrame(
        {
            "TransactionID": np.arange(1, n + 1, dtype=np.int64),
            "TransactionDT": np.concatenate(
                [np.full(n_d1, 130 * 86_400 + 100), np.full(n_d2, 131 * 86_400 + 100)]
            ),
            "TransactionAmt": np.full(n, 100.0),
            "isFraud": np.zeros(n, dtype=np.int64),
            "day": np.concatenate([np.full(n_d1, 130), np.full(n_d2, 131)]),
            "block": np.full(n, 5),
        }
    )
    # Mark exact frauds: idx 0 (hard reject, fraud), idx 1 (hard reject, good), idx 2 (top PD review, fraud)
    blind_df.loc[0, "isFraud"] = 1
    blind_df.loc[2, "isFraud"] = 1
    blind_df.loc[50, "isFraud"] = 1  # missed fraud

    feats_rows = [_base_feature_row(transaction_amt=100.0) for _ in range(n)]
    # Rows 0 and 1 trigger R01
    for idx in (0, 1):
        feats_rows[idx].update(card_mature_n=15, card_mature_rate=0.40, card_n1=6)
    blind_feats = pd.DataFrame(feats_rows)

    pds = np.full(n, 0.01)
    pds[2] = 0.90  # Highest non-hard PD on day 130
    pds[100] = 0.85  # Highest PD on day 131 (but K=0 on day 131!)

    policy_cfg = {
        "policy_version": "pol-fixture-test",
        "quantiles": {
            "q90_amt": 200.0,
            "q95_amt": 500.0,
            "q99_c_n1": 4.0,
            "q99_d_n7": 6.0,
            "q995_a_n1": 7.0,
            "q99_e_n1": 5.0,
        },
        "enabled_hard_rules": ["R01"],
        "enabled_soft_rules": [],
        "hard_reject_verified": True,
        "tau": 0.50,
    }

    res = run_fixed_capacity_backtest(
        blind_df, blind_feats, pds, policy_cfg, budgets=(0.01,)
    )
    dual = next(r for r in res["by_engine_budget"] if r["engine"] == "dual_engine")
    model = next(r for r in res["by_engine_budget"] if r["engine"] == "model_only")
    rules = next(r for r in res["by_engine_budget"] if r["engine"] == "rules_only")

    # Day 130 K=1, Day 131 K=0 -> total_capacity=1, zero_capacity_days=1
    assert dual["total_capacity"] == 1
    assert dual["zero_capacity_days"] == 1
    assert dual["reject_count"] == 2  # idx 0 (fraud), idx 1 (good)
    assert dual["review_count"] == 1  # idx 2 (fraud); hard rejects did NOT consume K=1!
    assert dual["intervened_count"] == 3
    assert dual["intervened_fraud_count"] == 2  # idx 0 + idx 2
    assert pytest.approx(dual["recall"], rel=1e-5) == 2.0 / 3.0
    assert pytest.approx(dual["precision"], rel=1e-5) == 2.0 / 3.0

    # model_only has 0 hard rejects -> reject_precision is None with reason
    assert model["reject_count"] == 0
    assert model["reject_precision"] is None
    assert model["null_reasons"]["reject_precision"] == "zero_hard_rejects"

    # rules_only has no soft rules enabled -> review_count == 0
    assert rules["review_count"] == 0
    assert rules["review_precision"] is None

    # Exact hand-calculated net benefit check:
    # dual: reject_fraud_amt=100, review_fraud_amt=100, review_count=1, reject_good=1, review_good=0
    # With h=0.8, c=5, w=50, u=0.05: 100 + 0.8*100 - 5*1 - 50*(1 + 0.05*0) = 180 - 5 - 50 = 125.00
    nb = compute_net_benefit(100.0, 100.0, 1, 1, 0, h=0.8, c=5.0, w=50.0, u=0.05)
    assert nb == 125.0
    assert dual["representative_net_benefit"] == 125.0
    assert len(res["economic_sensitivity_grid"]) == 24
