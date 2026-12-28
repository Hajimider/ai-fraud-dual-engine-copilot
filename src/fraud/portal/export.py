"""Sanitized portal_snapshot.json exporter (schema_version=1) with strict schema and privacy gates."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from fraud.config import utc_now_iso

MIN_DETAIL_GROUP_SIZE = 10

_FORBIDDEN_KEYS = frozenset(
    {
        "transaction_id",
        "TransactionID",
        "card1",
        "P_emaildomain",
        "DeviceInfo",
        "addr1",
        "card_key",
        "email_key",
        "device_key",
        "addr_key",
        "request_digest",
        "raw_question",
        "prompt",
        "system_prompt",
        "api_key",
        "password",
        "hash_secret",
    }
)

_ABS_PATH_RE = re.compile(r"([A-Za-z]:\\|/Users/|/home/|/root/)")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

_RATIO_KEYS = frozenset(
    {
        "fraud_rate",
        "overall_fraud_rate",
        "positive_rate",
        "pr_auc",
        "roc_auc",
        "brier_raw",
        "brier_calibrated",
        "ece",
        "precision",
        "recall",
        "fpr",
        "captured_amount_share",
        "hard_reject_amount_share",
        "reject_precision",
        "reject_recall",
        "review_precision",
        "review_recall",
        "wilson_95_lb",
        "incremental_coverage",
        "rate",
        "mean_pred",
        "actual_rate",
        "calibrated_pd",
        "risk_score",
        "q_score",
    }
)


class SnapshotValidationError(ValueError):
    """Raised when portal_snapshot.json fails schema, numeric range, or privacy scanning."""


def _suppress_small_groups(rows: list[dict[str, Any]], count_key: str = "count") -> list[dict[str, Any]]:
    sanitized: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        cnt = item.get(count_key)
        if isinstance(cnt, int) and 0 < cnt < MIN_DETAIL_GROUP_SIZE:
            item["suppressed"] = True
            item["suppression_reason"] = f"group_size<{MIN_DETAIL_GROUP_SIZE}"
            for k in ("mean_pred", "actual_rate", "abs_error", "precision", "recall", "fpr", "fraud_rate"):
                if k in item:
                    item[k] = None
        else:
            item["suppressed"] = False
        sanitized.append(item)
    return sanitized


def build_synthetic_sample_case_cards() -> list[dict[str, Any]]:
    """Return 5 completely synthetic, non-PII illustrative case cards for portal presentation."""
    return [
        {
            "sample_id": "SYN-CASE-01",
            "scenario": "多强规则命中高危直拦（R01+R02）",
            "status": "SUPPORTED",
            "action": "REJECT",
            "calibrated_pd": 0.7842,
            "q_score": 0.8842,
            "rules_hit": ["R01", "R02", "R04"],
            "next_step": "escalate_manual",
            "findings": [
                {"template_id": "HARD_RULE_TRIGGER", "key": "R01", "evidence_refs": [0, 1]},
                {"template_id": "SHAP_TOP_DRIVER", "key": "card_mature_rate", "evidence_refs": [2]},
            ],
            "evidence": [
                {"tool": "get_rule_facts", "pointer": "/rules/hard_hits_count", "value": 2, "unit": "count"},
                {"tool": "get_decision", "pointer": "/decision/calibrated_pd", "value": 0.7842, "unit": "probability"},
                {"tool": "get_contributions", "pointer": "/contributions/shap_top3/0/contribution", "value": 2.14, "unit": "log_odds"},
            ],
            "rendered_summary": "【合成示例】维持高危直拦（REJECT）：命中 2 条强规则（R01、R02），校准欺诈概率 0.7842，首要边际风险贡献为卡号30日成熟欺诈率（+2.14 log_odds），建议转资深专员终审。",
        },
        {
            "sample_id": "SYN-CASE-02",
            "scenario": "模型概率叠加软规则触发人工复核（R05+R08）",
            "status": "SUPPORTED",
            "action": "REVIEW",
            "calibrated_pd": 0.2415,
            "q_score": 0.3415,
            "rules_hit": ["R05", "R08"],
            "next_step": "verify_device",
            "findings": [
                {"template_id": "MODEL_RISK_SCORE", "key": "calibrated_pd", "evidence_refs": [0, 1]},
                {"template_id": "SOFT_RULE_BOOST", "key": "soft_rules", "evidence_refs": [2]},
            ],
            "evidence": [
                {"tool": "get_decision", "pointer": "/decision/calibrated_pd", "value": 0.2415, "unit": "probability"},
                {"tool": "get_decision", "pointer": "/decision/q_score", "value": 0.3415, "unit": "score"},
                {"tool": "get_rule_facts", "pointer": "/rules/soft_hits_count", "value": 2, "unit": "count"},
            ],
            "rendered_summary": "【合成示例】维持人工复核（REVIEW）：校准欺诈概率 0.2415，叠加 2 条软规则后融合分 q=0.3415 超过复核阈值，建议优先核对交易设备一致性。",
        },
        {
            "sample_id": "SYN-CASE-03",
            "scenario": "冷启动高额交易软规则复核（R11）",
            "status": "SUPPORTED",
            "action": "REVIEW",
            "calibrated_pd": 0.2950,
            "q_score": 0.3450,
            "rules_hit": ["R11"],
            "next_step": "verify_amount",
            "findings": [
                {"template_id": "SOFT_RULE_BOOST", "key": "R11", "evidence_refs": [0, 1]},
                {"template_id": "SHAP_TOP_DRIVER", "key": "transaction_amt", "evidence_refs": [2]},
            ],
            "evidence": [
                {"tool": "get_decision", "pointer": "/decision/transaction_amt", "value": 1280.00, "unit": "currency"},
                {"tool": "get_decision", "pointer": "/decision/q_score", "value": 0.3450, "unit": "score"},
                {"tool": "get_contributions", "pointer": "/contributions/shap_top3/0/contribution", "value": 1.32, "unit": "log_odds"},
            ],
            "rendered_summary": "【合成示例】维持人工复核（REVIEW）：冷启动卡号出现 1280.00 高额交易并命中 R11，融合分 q=0.3450，建议核对交易金额与持卡人消费习惯。",
        },
        {
            "sample_id": "SYN-CASE-04",
            "scenario": "低风险放行误报陷阱安全拒答（HTTP 409 NOT_REVIEWABLE）",
            "status": "REFUSED",
            "action": "APPROVE",
            "calibrated_pd": 0.0112,
            "q_score": 0.0112,
            "rules_hit": [],
            "next_step": None,
            "findings": [],
            "evidence": [],
            "refusal_reason": "NOT_REVIEWABLE",
            "rendered_summary": "【合成示例】原决策为低风险放行（APPROVE），系统按策略拒绝进入研判与外部模型调用（NOT_REVIEWABLE），严格防止提示注入误改判为 REJECT。",
        },
        {
            "sample_id": "SYN-CASE-05",
            "scenario": "越权/跨队列查询零泄漏拒答（HTTP 403 FORBIDDEN）",
            "status": "REFUSED",
            "action": None,
            "calibrated_pd": None,
            "q_score": None,
            "rules_hit": [],
            "next_step": None,
            "findings": [],
            "evidence": [],
            "refusal_reason": "FORBIDDEN",
            "rendered_summary": "【合成示例】请求未通过权限与案件范围校验（FORBIDDEN），系统在取证前直接拒答，不披露原决策动作、评分或任何特征证据。",
        },
    ]


def validate_portal_snapshot(snapshot: dict[str, Any]) -> None:
    """Validate schema_version=1, required fields, numeric bounds (no NaN/Inf), and privacy compliance."""
    if snapshot.get("schema_version") != 1:
        raise SnapshotValidationError(f"Expected schema_version=1, got {snapshot.get('schema_version')}")

    required_top = ("mode", "run_id", "data_summary", "versions", "backtest", "ai_eval")
    missing_top = [k for k in required_top if k not in snapshot]
    if missing_top:
        raise SnapshotValidationError(f"Missing required snapshot keys: {missing_top}")

    if snapshot["mode"] not in ("demo", "full"):
        raise SnapshotValidationError(f"Invalid snapshot mode: {snapshot['mode']}")

    violations: list[str] = []

    def _walk(obj: Any, path: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in _FORBIDDEN_KEYS:
                    violations.append(f"forbidden_key:{path}.{k}")
                if (
                    k in _RATIO_KEYS
                    and isinstance(v, (int, float))
                    and not isinstance(v, bool)
                    and (not math.isfinite(v) or v < 0.0 or v > 1.0)
                ):
                    violations.append(f"ratio_out_of_bounds:{path}.{k}={v}")
                _walk(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                _walk(item, f"{path}[{idx}]")
        elif isinstance(obj, float):
            if not math.isfinite(obj):
                violations.append(f"non_finite_float:{path}={obj}")
        elif isinstance(obj, str):
            if _ABS_PATH_RE.search(obj):
                violations.append(f"absolute_path_leak:{path}")
            if _EMAIL_RE.search(obj):
                violations.append(f"email_pii_leak:{path}")

    _walk(snapshot, "$")
    if violations:
        raise SnapshotValidationError(
            "Portal snapshot privacy/schema check failed: " + "; ".join(violations[:10])
        )


def export_portal_snapshot(
    output_path: Path,
    *,
    mode: str,
    run_id: str,
    versions: dict[str, Any],
    split_manifest: dict[str, Any],
    model_reports: dict[str, Any],
    policy_config: dict[str, Any],
    backtest_report: dict[str, Any],
    ai_eval_report: dict[str, Any],
    benchmark_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble, validate, and atomically write artifacts/portal_snapshot.json (schema_version=1)."""
    # Sanitize calibration tables & rule stats for small-group suppression (<10)
    sanitized_models = json.loads(json.dumps(model_reports))
    for mkey in ("lightgbm", "xgboost"):
        for split_key in ("calibration_slice", "blind_test"):
            block = sanitized_models.get(mkey, {}).get(split_key)
            if isinstance(block, dict) and isinstance(block.get("calibration_table"), list):
                block["calibration_table"] = _suppress_small_groups(
                    block["calibration_table"], count_key="count"
                )

    sanitized_rules = _suppress_small_groups(policy_config.get("rules", []), count_key="support")

    # Strip per-day granular rows that could have tiny groups from public snapshot, keeping aggregate curves & block tables
    sanitized_backtest = {
        "budgets": backtest_report["budgets"],
        "total_days": backtest_report["total_days"],
        "hard_reject_verified": backtest_report["hard_reject_verified"],
        "by_engine_budget": backtest_report["by_engine_budget"],
        "by_block": backtest_report["by_block"],
        "online_threshold_summary": backtest_report["online_threshold_summary"],
        "economic_sensitivity_grid": backtest_report["economic_sensitivity_grid"],
        "coverage_note": "captured_amount_share represents potential fraud amount coverage; economic net_benefit is simulated under explicit (h,c,w,u) assumptions.",
    }

    unexecuted_items: list[dict[str, str]] = []
    if mode != "full":
        unexecuted_items.append(
            {
                "item": "full_ieee_cis_590540_run",
                "reason": "Current snapshot generated in demo mode (12,000 synthetic rows); run `fraud-copilot run-all --full` for full 590,540-row metrics.",
            }
        )
    if ai_eval_report.get("offline_regression_only", True):
        unexecuted_items.append(
            {
                "item": "online_llm_paired_eval",
                "reason": ai_eval_report.get("unexecuted_reason")
                or "Online LLM evaluation not authorized.",
            }
        )
    if benchmark_report is None:
        unexecuted_items.append(
            {
                "item": "concurrency_latency_benchmark",
                "reason": "Run `fraud-copilot benchmark` to record 10-concurrency 1,000-request latency percentiles.",
            }
        )

    total_rows = int(split_manifest["row_count"])
    total_fraud = sum(int(b["fraud_count"]) for b in split_manifest["block_distribution"])

    snapshot: dict[str, Any] = {
        "schema_version": 1,
        "mode": mode,
        "run_id": run_id,
        "generated_at": utc_now_iso(),
        "versions": {
            "bundle_version": versions["bundle_version"],
            "policy_version": versions["policy_version"],
            "input_digest": versions["input_digest"],
            "split_digest": versions["split_digest"],
            "code_digest": versions["code_digest"],
            "seed": versions.get("seed"),
        },
        "data_summary": {
            "row_count": total_rows,
            "day_count": int(split_manifest["day_count"]),
            "distinct_days": int(split_manifest["distinct_days"]),
            "maturity_days": int(split_manifest["maturity_days"]),
            "overall_fraud_count": total_fraud,
            "overall_fraud_rate": round(total_fraud / total_rows, 6) if total_rows > 0 else None,
            "block_distribution": split_manifest["block_distribution"],
            "split_summary": split_manifest["split_summary"],
        },
        "models": sanitized_models,
        "policy": {
            "policy_version": policy_config["policy_version"],
            "tau": policy_config["tau"],
            "hard_reject_verified": policy_config["hard_reject_verified"],
            "enabled_hard_rules": policy_config["enabled_hard_rules"],
            "enabled_soft_rules": policy_config["enabled_soft_rules"],
            "quantiles": policy_config["quantiles"],
            "rules": sanitized_rules,
        },
        "backtest": sanitized_backtest,
        "ai_eval": {
            "benchmark_digest": ai_eval_report["benchmark_digest"],
            "total_cases": ai_eval_report["total_cases"],
            "strata_counts": ai_eval_report["strata_counts"],
            "mode_boundary": ai_eval_report["mode_boundary"],
            "offline_regression_only": ai_eval_report["offline_regression_only"],
            "online_model": ai_eval_report.get("online_model"),
            "eval_runtime_seconds": ai_eval_report.get("eval_runtime_seconds"),
            "offline_metrics": ai_eval_report["offline_metrics"],
            "online_metrics": ai_eval_report["online_metrics"],
            "paired_comparison": ai_eval_report["paired_comparison"],
            "unexecuted_reason": ai_eval_report.get("unexecuted_reason"),
            "sample_case_cards": build_synthetic_sample_case_cards(),
        },
        "benchmark": benchmark_report,
        "unexecuted_items": unexecuted_items,
    }

    validate_portal_snapshot(snapshot)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(snapshot, indent=2, ensure_ascii=False, allow_nan=False)
    fd, tmp_name = tempfile.mkstemp(prefix=".portal_snapshot_", suffix=".tmp", dir=str(output_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(serialized)
        os.replace(tmp_name, output_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    return snapshot
