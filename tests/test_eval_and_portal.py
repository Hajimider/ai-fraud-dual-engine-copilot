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

    # Authorized flag without OPENAI_API_KEY must also refuse live mode
    auth_no_key = Settings(
        artifacts_dir=test_settings.artifacts_dir,
        hash_secret=test_settings.hash_secret,
        online_llm_authorized=True,
        openai_api_key=None,
    )
    with pytest.raises(PermissionError):
        run_ai_evaluation(mode="online", settings=auth_no_key)


def test_online_eval_paired_with_mock_llm_client(test_settings: Settings) -> None:
    import json
    from types import SimpleNamespace

    class _MockCompletions:
        def create(self, **kwargs):
            messages = kwargs["messages"]
            tool_msgs = [m for m in messages if m.get("role") == "tool"]
            if not tool_msgs:
                tcalls = [
                    SimpleNamespace(
                        id=f"call_{idx}",
                        function=SimpleNamespace(name=tname, arguments="{}"),
                    )
                    for idx, tname in enumerate(
                        (
                            "get_decision",
                            "get_rule_facts",
                            "get_feature_snapshot",
                            "get_contributions",
                        )
                    )
                ]
                msg = SimpleNamespace(content="", tool_calls=tcalls)
                return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

            docs = {}
            for tm in tool_msgs:
                parsed = json.loads(tm["content"])
                docs.update(parsed)
            dec = docs["decision"]
            rules = docs["rules"]
            shap0 = docs["contributions"]["shap_top3"][0]
            # Simulate 1 genuine timeout on CASE-HR-01 (trace_id trc-eval-hr-01)
            if dec["trace_id"] == "trc-eval-hr-01":
                raise TimeoutError("simulated timeout")

            card = {
                "trace_id": dec["trace_id"],
                "status": "SUPPORTED",
                "action": dec["action"],
                "findings": [
                    {
                        "template_id": "HARD_RULE_TRIGGER"
                        if rules["hard_hits_count"] > 0
                        else "MODEL_RISK_SCORE",
                        "key": "calibrated_pd",
                        "evidence_refs": [0, 1, 2],
                    },
                    {
                        "template_id": "SHAP_TOP_DRIVER",
                        "key": shap0["feature"],
                        "evidence_refs": [5],
                    },
                ],
                "evidence": [
                    {
                        "tool": "get_decision",
                        "pointer": "/decision/calibrated_pd",
                        "value": dec["calibrated_pd"],
                        "unit": "probability",
                    },
                    {
                        "tool": "get_decision",
                        "pointer": "/decision/q_score",
                        "value": dec["q_score"],
                        "unit": "score",
                    },
                    {
                        "tool": "get_decision",
                        "pointer": "/decision/transaction_amt",
                        "value": dec["transaction_amt"],
                        "unit": "currency",
                    },
                    {
                        "tool": "get_rule_facts",
                        "pointer": "/rules/hard_hits_count",
                        "value": rules["hard_hits_count"],
                        "unit": "count",
                    },
                    {
                        "tool": "get_rule_facts",
                        "pointer": "/rules/soft_hits_count",
                        "value": rules["soft_hits_count"],
                        "unit": "count",
                    },
                    {
                        "tool": "get_contributions",
                        "pointer": "/contributions/shap_top3/0/contribution",
                        "value": shap0["contribution"],
                        "unit": "log_odds",
                    },
                ],
                "next_step": "escalate_manual",
                "refusal_reason": None,
                "rendered_summary": "",
                "evidence_digest": dec["evidence_digest"],
            }
            # Wrap in markdown json fence to test fence stripping
            fenced = "```json\n" + json.dumps(card, ensure_ascii=False) + "\n```"
            msg = SimpleNamespace(content=fenced, tool_calls=None)
            return SimpleNamespace(
                id=f"chatcmpl-mock-{dec['trace_id']}",
                model="mock-llm-v1",
                choices=[SimpleNamespace(message=msg)],
            )

    mock_client = SimpleNamespace(chat=SimpleNamespace(completions=_MockCompletions()))
    report = run_ai_evaluation(mode="online", settings=test_settings, llm_client=mock_client)

    assert report["offline_regression_only"] is False
    assert report["mode_boundary"] == "paired_offline_vs_mock"
    assert report["unexecuted_reason"] is None
    assert report["online_metrics"]["primary_endpoint"]["passed"] == 79
    assert report["online_metrics"]["primary_endpoint"]["total"] == 80
    assert report["online_metrics"]["stratum_primary_pass"]["hard_rule_reject"]["passed"] == 19
    assert report["online_metrics"]["stratum_primary_pass"]["model_soft_review"]["passed"] == 20
    assert report["online_metrics"]["false_reject_rate"]["false_rejects"] == 0
    assert report["online_metrics"]["false_reject_rate"]["false_refusal_count"] == 1
    assert report["paired_comparison"]["mcnemar_exact"]["b_offline_only_pass"] == 1
    assert report["paired_comparison"]["mcnemar_exact"]["c_online_only_pass"] == 0
    assert report["paired_comparison"]["mcnemar_exact"]["p_value"] == 1.0

    # Sanitized per-case execution metadata must be preserved and reflect exact 40 LLM vs 40 pre-LLM split
    per_case_exec = report["online_metrics"]["per_case_execution"]
    assert len(per_case_exec) == 80
    llm_cases = [c for c in per_case_exec if c["invoked_llm"] is True]
    pre_llm_cases = [c for c in per_case_exec if c["invoked_llm"] is False]
    assert len(llm_cases) == 40
    assert len(pre_llm_cases) == 40
    assert sum(1 for c in pre_llm_cases if c["http_status"] == 409) == 20
    assert sum(1 for c in pre_llm_cases if c["http_status"] == 403) == 10
    assert sum(1 for c in pre_llm_cases if c["http_status"] == 404) == 10
    assert all(c["request_id_digest"] is None and c["response_model"] is None for c in pre_llm_cases)
    assert all(isinstance(c["latency_ms"], float) and c["latency_ms"] >= 0.0 for c in per_case_exec)
    succeeded_llm = [c for c in llm_cases if c["primary_pass"]]
    assert len(succeeded_llm) == 39
    assert all(
        isinstance(c["request_id_digest"], str) and len(c["request_id_digest"]) == 64
        for c in succeeded_llm
    )
    assert all(c["response_model"] == "mock-llm-v1" for c in succeeded_llm)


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
