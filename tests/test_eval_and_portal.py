"""Tests for 80-case frozen AI Eval, exact McNemar + Stratified Bootstrap CI, and Portal Privacy Scanner."""

from __future__ import annotations

import copy
import math

import pytest

from fraud.config import Settings
from fraud.evaluation.benchmark import STRATA_ORDER
from fraud.evaluation.runner import run_ai_evaluation
from fraud.evaluation.stats import (
    exact_mcnemar_test,
    paired_evaluation_comparison,
    stratified_paired_bootstrap_ci,
)
from fraud.portal.export import (
    SnapshotValidationError,
    build_synthetic_sample_case_cards,
    validate_portal_snapshot,
)


def test_offline_80_case_ai_eval_passes_100_percent(test_settings: Settings) -> None:
    report = run_ai_evaluation(mode="offline", settings=test_settings)
    assert report["total_cases"] == 80
    assert report["offline_regression_only"] is True
    assert report["online_metrics"] is None
    assert report["paired_comparison"] is None

    off = report["offline_metrics"]
    assert off["primary_endpoint"]["passed"] == 80
    assert off["primary_endpoint"]["total"] == 80
    assert off["primary_endpoint"]["rate"] == 1.0
    assert off["numeric_zero_hallucination"]["rate"] == 1.0
    assert off["action_accuracy"]["rate"] == 1.0
    assert off["evidence_chain_pass_rate"]["rate"] == 1.0
    assert off["false_reject_rate"]["rate"] == 0.0
    assert off["false_reject_rate"]["false_refusal_count"] == 0


def test_online_eval_refuses_without_authorization(test_settings: Settings) -> None:
    with pytest.raises(PermissionError):
        run_ai_evaluation(mode="online", settings=test_settings)


def test_paired_statistics_zero_discordant_and_reproducible_bootstrap() -> None:
    strata = [st for st in STRATA_ORDER for _ in range(20)]
    all_true = [True] * 80

    # Zero discordant pairs: p = 1.0, CI = [0.0, 0.0]
    mc0 = exact_mcnemar_test(all_true, all_true)
    assert mc0["b_offline_only_pass"] == 0
    assert mc0["c_online_only_pass"] == 0
    assert mc0["p_value"] == 1.0

    bs0 = stratified_paired_bootstrap_ci(strata, all_true, all_true, n_resamples=10_000, seed=2026)
    assert bs0["observed_diff_online_minus_offline"] == 0.0
    assert bs0["ci_95_low"] == 0.0
    assert bs0["ci_95_high"] == 0.0

    # Discordant fixture: offline fails 10 cases, online fails 2 cases (b=2, c=10)
    off = [True] * 80
    on = [True] * 80
    for i in range(10):
        off[i] = False
    for i in (20, 21):
        on[i] = False

    cmp1 = paired_evaluation_comparison(strata, off, on, n_resamples=10_000, seed=2026)
    cmp2 = paired_evaluation_comparison(strata, off, on, n_resamples=10_000, seed=2026)
    assert cmp1 == cmp2  # 100% deterministic with seed=2026
    assert cmp1["mcnemar_exact"]["b_offline_only_pass"] == 2
    assert cmp1["mcnemar_exact"]["c_online_only_pass"] == 10
    assert cmp1["mcnemar_exact"]["p_value"] < 0.05
    assert cmp1["stratified_bootstrap"]["observed_diff_online_minus_offline"] == pytest.approx(0.10)
    assert cmp1["stratified_bootstrap"]["ci_95_low"] > 0.0


def test_portal_snapshot_schema_and_privacy_scanner() -> None:
    valid_snapshot = {
        "schema_version": 1,
        "mode": "demo",
        "run_id": "demo_20261226T000000Z",
        "versions": {"bundle_version": "b1", "policy_version": "p1"},
        "data_summary": {
            "row_count": 12000,
            "day_count": 182,
            "maturity_days": 7,
            "overall_fraud_rate": 0.04,
            "block_distribution": [],
        },
        "backtest": {"budgets": [0.01], "by_engine_budget": []},
        "ai_eval": {
            "total_cases": 80,
            "offline_regression_only": True,
            "sample_case_cards": build_synthetic_sample_case_cards(),
        },
    }
    validate_portal_snapshot(valid_snapshot)

    # Reject NaN
    bad_nan = copy.deepcopy(valid_snapshot)
    bad_nan["data_summary"]["overall_fraud_rate"] = math.nan
    with pytest.raises(SnapshotValidationError):
        validate_portal_snapshot(bad_nan)

    # Reject ratio > 1
    bad_ratio = copy.deepcopy(valid_snapshot)
    bad_ratio["data_summary"]["overall_fraud_rate"] = 1.5
    with pytest.raises(SnapshotValidationError):
        validate_portal_snapshot(bad_ratio)

    # Reject raw transaction_id key
    bad_key = copy.deepcopy(valid_snapshot)
    bad_key["backtest"]["transaction_id"] = 2987000
    with pytest.raises(SnapshotValidationError):
        validate_portal_snapshot(bad_key)

    # Reject absolute Windows path leak
    bad_path = copy.deepcopy(valid_snapshot)
    bad_path["run_id"] = r"D:\secret\local\path"
    with pytest.raises(SnapshotValidationError):
        validate_portal_snapshot(bad_path)

    # Reject email PII leak
    bad_email = copy.deepcopy(valid_snapshot)
    bad_email["ai_eval"]["leak"] = "victim@example.com"
    with pytest.raises(SnapshotValidationError):
        validate_portal_snapshot(bad_email)
