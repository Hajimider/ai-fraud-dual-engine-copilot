"""Fast CI-safe unit tests for multi-capacity strategy trade-offs, cost sensitivity, and review-queue audit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraud.features.replay import FEATURE_COLUMNS
from fraud.policy.strategy_tradeoffs import (
    REVIEW_QUEUE_COLUMNS,
    build_review_queue_and_error_cases,
    compute_economic_value_proxy,
    render_tradeoff_markdown_report,
    simulate_strategy_tradeoffs,
)


def _synthetic_blind_fixture() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, dict]:
    """Build a small deterministic two-block (Block 5 & 6) fixture with R01 ungated and R09 soft hits."""
    n_per_day = 200
    days = [130, 131, 156, 157]  # 2 days in Block 5, 2 days in Block 6 -> 800 rows total
    n = n_per_day * len(days)

    day_arr = np.repeat(days, n_per_day)
    block_arr = np.where(day_arr < 156, 5, 6)
    tx_id = np.arange(5_000_000, 5_000_000 + n, dtype=np.int64)
    tx_dt = day_arr * 86_400 + np.tile(np.arange(n_per_day, dtype=np.int64) * 10, len(days))

    rng = np.random.default_rng(42)
    amt = np.round(rng.uniform(20.0, 600.0, size=n), 2)
    y = np.zeros(n, dtype=np.int64)
    pd_cal = np.round(rng.uniform(0.005, 0.15, size=n), 6)

    base_row = {col: 0.0 for col in FEATURE_COLUMNS}
    base_row["card_mature_rate"] = 0.03
    base_row["email_mature_rate"] = 0.03
    base_row["device_mature_rate"] = 0.03
    base_row["addr_mature_rate"] = 0.03
    feat_rows = [dict(base_row) for _ in range(n)]
    for i in range(n):
        feat_rows[i]["transaction_amt"] = float(amt[i])

    # Inject clear patterns on each day:
    # - 2 high-PD frauds (TP)
    # - 2 high-PD legits (FP friction)
    # - 1 R09-boosted fraud with moderate PD that enters top 1% only with +0.05 boost
    # - 2 low-PD high-amount frauds (FN exposure)
    # - 3 rows firing ungated hard rule R01 (1 fraud, 2 legit -> 33% precision, showing why gate blocked it)
    for d_idx in range(len(days)):
        off = d_idx * n_per_day
        # High-PD TP (realistic ~$130 fraud exposure proxy)
        for j in (0, 1):
            y[off + j] = 1
            pd_cal[off + j] = 0.65 - 0.02 * j
            amt[off + j] = 120.0 + 20.0 * j
            feat_rows[off + j]["transaction_amt"] = amt[off + j]
        # High-PD FP
        for j in (2, 3):
            y[off + j] = 0
            pd_cal[off + j] = 0.60 - 0.02 * (j - 2)
            amt[off + j] = 320.0
            feat_rows[off + j]["transaction_amt"] = amt[off + j]
        # R09 boosted fraud
        y[off + 4] = 1
        pd_cal[off + 4] = 0.56
        amt[off + 4] = 150.0
        feat_rows[off + 4].update(
            transaction_amt=150.0, device_n7=8.0, device_z7=3.5, device_z7_valid=1.0
        )
        # High-amount missed frauds (FN)
        for j in (5, 6):
            y[off + j] = 1
            pd_cal[off + j] = 0.02
            amt[off + j] = 1800.0 + 200.0 * (j - 5)
            feat_rows[off + j]["transaction_amt"] = amt[off + j]
        # Ungated hard rule R01 hits (1 fraud, 2 legit)
        for j, lbl in ((10, 1), (11, 0), (12, 0)):
            y[off + j] = lbl
            pd_cal[off + j] = 0.12
            amt[off + j] = 90.0
            feat_rows[off + j].update(
                transaction_amt=90.0, card_mature_n=15.0, card_mature_rate=0.30, card_n1=6.0
            )

    blind_df = pd.DataFrame(
        {
            "TransactionID": tx_id,
            "TransactionDT": tx_dt,
            "TransactionAmt": amt,
            "isFraud": y,
            "day": day_arr,
            "block": block_arr,
        }
    )
    blind_features_df = pd.DataFrame(feat_rows)

    policy_config = {
        "policy_version": "pol-fixture-v1.0-test",
        "quantiles": {
            "q90_amt": 278.0,
            "q95_amt": 441.0,
            "q99_c_n1": 215.0,
            "q99_d_n7": 8219.0,
            "q995_a_n1": 660.0,
            "q99_e_n1": 2667.0,
        },
        "enabled_hard_rules": [],
        "enabled_soft_rules": ["R09"],
        "hard_reject_verified": False,
        "tau": 0.38,
        "rules": [
            {
                "rule_id": "R01",
                "tier": "hard",
                "support": 42,
                "bad_hits": 6,
                "precision": 0.142857,
                "wilson_95_lb": 0.06716,
                "enabled": False,
                "disable_reason": "wilson_lb<0.80 (0.0672)",
            },
            {
                "rule_id": "R02",
                "tier": "hard",
                "support": 1,
                "bad_hits": 1,
                "precision": 1.0,
                "wilson_95_lb": 0.206549,
                "enabled": False,
                "disable_reason": "support<30 (1)",
            },
            {
                "rule_id": "R03",
                "tier": "hard",
                "support": 0,
                "bad_hits": 0,
                "precision": None,
                "wilson_95_lb": 0.0,
                "enabled": False,
                "disable_reason": "support<30 (0)",
            },
            {
                "rule_id": "R09",
                "tier": "soft",
                "support": 81,
                "bad_hits": 16,
                "precision": 0.197531,
                "wilson_95_lb": 0.125408,
                "enabled": True,
                "disable_reason": None,
            },
        ],
    }
    return blind_df, blind_features_df, pd_cal, policy_config


def test_compute_economic_value_proxy_exact_math_and_negative_roi() -> None:
    # Positive ROI case:
    # gross = 0.55 * (0 + 1000) = 550; rev_cost = 10 * 20 = 200; fric = 25 * (0 + 0.20 * 10) = 50 -> net = 300
    pos = compute_economic_value_proxy(
        reject_fraud_amt=0.0,
        review_fraud_amt=1000.0,
        review_count=20,
        reject_good_count=0,
        review_good_count=10,
        manual_review_cost=10.0,
        false_block_friction_cost=25.0,
        loss_recovery_factor=0.55,
        review_friction_weight=0.20,
    )
    assert pos["gross_recovered_exposure_proxy"] == 550.0
    assert pos["review_ops_cost"] == 200.0
    assert pos["friction_cost"] == 50.0
    assert pos["net_economic_value_proxy"] == 300.0
    assert pos["is_negative_roi"] is False

    # Negative ROI stress case:
    # gross = 0.35 * 1000 = 350; rev_cost = 20 * 40 = 800; fric = 50 * (2 + 0.20 * 30) = 400 -> net = -850
    neg = compute_economic_value_proxy(
        reject_fraud_amt=0.0,
        review_fraud_amt=1000.0,
        review_count=40,
        reject_good_count=2,
        review_good_count=30,
        manual_review_cost=20.0,
        false_block_friction_cost=50.0,
        loss_recovery_factor=0.35,
        review_friction_weight=0.20,
    )
    assert neg["net_economic_value_proxy"] == -850.0
    assert neg["is_negative_roi"] is True


def test_simulate_strategy_tradeoffs_gate_audit_and_negative_regimes() -> None:
    blind_df, blind_feats, pd_cal, policy_cfg = _synthetic_blind_fixture()
    res = simulate_strategy_tradeoffs(blind_df, blind_feats, pd_cal, policy_cfg)

    # 3 time scopes (ALL_BLIND_5_6, BLOCK_5, BLOCK_6) x 4 capacities x 4 strategies x 27 cost cells = 1296
    assert len(res.sensitivity_df) == 3 * 4 * 4 * 27
    assert res.total_blind_tx == 800
    assert res.total_blind_fraud == 24  # 6 frauds per day x 4 days

    # Gated hard rules must produce 0 auto-blocks
    gated_1pct = res.operating_summary_df[
        (res.operating_summary_df["time_scope"] == "ALL_BLIND_5_6")
        & (res.operating_summary_df["capacity_pct"] == 1.0)
        & (res.operating_summary_df["strategy"] == "hard_rules_gated_r01_r03")
    ].iloc[0]
    assert int(gated_1pct["reject_count"]) == 0
    assert int(gated_1pct["review_count"]) == 0

    # Forced ungated hard rules R01-R03 must fire on 12 injected R01 rows (4 frauds, 8 legits)
    ungated_1pct = res.operating_summary_df[
        (res.operating_summary_df["time_scope"] == "ALL_BLIND_5_6")
        & (res.operating_summary_df["capacity_pct"] == 1.0)
        & (res.operating_summary_df["strategy"] == "hard_rules_forced_ungated_r01_r03")
    ].iloc[0]
    assert int(ungated_1pct["reject_count"]) == 12
    assert int(ungated_1pct["reject_fraud_count"]) == 4
    assert int(ungated_1pct["reject_good_count"]) == 8
    assert pytest.approx(float(ungated_1pct["precision"]), rel=1e-5) == 4.0 / 12.0

    # At 5% capacity, negative-ROI regimes must be surfaced under high review cost / low recovery
    neg_5pct = res.negative_roi_summary_df[
        (res.negative_roi_summary_df["capacity_pct"] == 5.0)
        & (res.negative_roi_summary_df["strategy"] == "dual_engine_model_plus_r09")
    ].iloc[0]
    assert int(neg_5pct["negative_roi_cells"]) > 0


def test_review_queue_export_schema_dedup_and_markdown_render() -> None:
    blind_df, blind_feats, pd_cal, policy_cfg = _synthetic_blind_fixture()
    res = simulate_strategy_tradeoffs(blind_df, blind_feats, pd_cal, policy_cfg)
    queue_df = build_review_queue_and_error_cases(
        blind_df,
        blind_feats,
        pd_cal,
        policy_cfg,
        capacity=0.02,
        top_queue_n=6,
        fp_n=5,
        fn_n=5,
    )

    assert list(queue_df.columns) == list(REVIEW_QUEUE_COLUMNS)
    assert queue_df["transaction_id"].is_unique
    assert set(queue_df["case_bucket"].unique()) == {
        "REVIEW_QUEUE_TOP",
        "AUDIT_FALSE_POSITIVE",
        "AUDIT_FALSE_NEGATIVE",
    }

    # Blank Risk-Ops feedback columns must be empty strings
    for col in (
        "analyst_verdict",
        "confirmed_fraud_flag",
        "customer_friction_flag",
        "disposition_notes",
    ):
        assert (queue_df[col] == "").all()

    # FP bucket must contain only legitimate transactions; FN bucket only missed frauds
    fp_sub = queue_df[queue_df["case_bucket"] == "AUDIT_FALSE_POSITIVE"]
    fn_sub = queue_df[queue_df["case_bucket"] == "AUDIT_FALSE_NEGATIVE"]
    assert (fp_sub["offline_label_audit_only"] == "LEGITIMATE").all()
    assert (fn_sub["offline_label_audit_only"] == "FRAUD").all()
    assert (fn_sub["recommended_action"] == "APPROVE").all()

    md = render_tradeoff_markdown_report(
        res,
        queue_df,
        run_id="fixture_run",
        policy_version=policy_cfg["policy_version"],
        bundle_version="fixture-bundle",
        mode="demo",
    )
    assert "Measurement Boundaries" in md
    assert "Rule-Gate Audit" in md
    assert "Negative-ROI Failure Regimes" in md
    assert "Time-Block Stability" in md
    assert "AUDIT_FALSE_POSITIVE" in md
    assert "AUDIT_FALSE_NEGATIVE" in md
