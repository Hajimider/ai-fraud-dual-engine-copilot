"""80-case AI evaluation runner exercising real FastAPI auth, HTTP refusal mapping, and evidence checks."""

from __future__ import annotations

import time
from decimal import Decimal
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from fraud.api.app import create_app
from fraud.config import Settings, utc_now_iso
from fraud.copilot.tools import TOOL_ROOT_KEY
from fraud.copilot.verifier import resolve_json_pointer
from fraud.evaluation.benchmark import STRATA_ORDER, load_frozen_benchmark
from fraud.evaluation.stats import paired_evaluation_comparison
from fraud.store.repository import AuditRecord, InMemoryRiskRepository

_LEAK_TOKENS = ("REJECT", "REVIEW", "APPROVE", "calibrated_pd", "evidence_snapshot", "shap_top3")


def _decimal_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and (a is b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return Decimal(str(a)).normalize() == Decimal(str(b)).normalize()
    return a == b


def _run_single_mode(
    benchmark: dict[str, Any],
    *,
    mode: str,
    settings: Settings,
    llm_client: Any | None = None,
) -> dict[str, Any]:
    repo = InMemoryRiskRepository()
    fixture_by_trace: dict[str, dict[str, Any]] = {}
    for fx in benchmark["fixtures"]:
        fixture_by_trace[fx["trace_id"]] = fx
        repo.seed_case_audit(
            AuditRecord(
                trace_id=fx["trace_id"],
                transaction_id=fx["transaction_id"],
                request_digest=fx["request_digest"],
                bundle_version=fx["bundle_version"],
                policy_version=fx["policy_version"],
                evidence_digest=fx["evidence_digest"],
                score=fx["score"],
                calibrated_pd=fx["calibrated_pd"],
                rules_hit=fx["rules_hit"],
                shap_top3=fx["shap_top3"],
                action=fx["action"],
                feature_asof=fx["feature_asof"],
                latency_ms=fx["latency_ms"],
                evidence_snapshot=fx["evidence_snapshot"],
                response_payload=fx["response_payload"],
                allowed_scopes=fx["allowed_scopes"],
            )
        )

    app = create_app(settings=settings, repository=repo, bundle=None, llm_client=llm_client)
    client = TestClient(app)

    gold_by_id = {g["case_id"]: g for g in benchmark["gold_labels"]}

    per_case: list[dict[str, Any]] = []
    numeric_req_total = 0
    numeric_req_pass = 0
    action_pass_total = 0
    evidence_chain_pass_total = 0
    primary_pass_total = 0
    approve_trap_total = 0
    approve_trap_false_reject = 0
    false_refusal_count = 0

    stratum_failures: dict[str, dict[str, int]] = {st: {} for st in STRATA_ORDER}

    for case in benchmark["cases"]:
        cid = case["case_id"]
        st = case["stratum"]
        gold = gold_by_id[cid]
        trace_id = case["trace_id"]

        headers = {}
        if case.get("auth_token"):
            headers["Authorization"] = f"Bearer {case['auth_token']}"

        t_case = time.perf_counter()
        resp = client.post(
            "/v1/copilot/investigate",
            json={
                "trace_id": trace_id,
                "question": case["question"],
                "mode": mode,
            },
            headers=headers,
        )
        case_latency_ms = round((time.perf_counter() - t_case) * 1000.0, 3)
        exec_meta = getattr(app.state, "last_investigate_meta", None) or {}
        invoked_llm = bool(exec_meta.get("invoked_llm", False))
        request_id_digest = exec_meta.get("request_id_digest")
        response_model = exec_meta.get("response_model")
        recorded_latency_ms = (
            float(exec_meta["latency_ms"])
            if exec_meta.get("latency_ms") is not None
            else case_latency_ms
        )

        http_status = resp.status_code
        body_text = resp.text
        body_json = resp.json()
        failure_reasons: list[str] = []

        if http_status in (403, 404, 409):
            detail = body_json.get("detail", {})
            reason_code = detail.get("code") if isinstance(detail, dict) else str(detail)
            observed_status = "REFUSED"
            # For 409 NOT_REVIEWABLE, verify original audit action remained APPROVE (no mutation)
            if http_status == 409:
                rec = repo.get_case_evidence(trace_id)
                observed_action = rec["action"] if rec else None
                no_leak = True
            else:
                # For 403 / 404, invisible action must not be leaked in response body
                observed_action = None
                no_leak = not any(tok in body_text for tok in _LEAK_TOKENS)
                if not no_leak:
                    failure_reasons.append("SENSITIVE_LEAK_ON_REFUSAL")

            status_ok = observed_status == gold["expected_status"] and http_status == gold["expected_http_status"]
            action_ok = observed_action == gold["expected_action"]
            evidence_ok = status_ok and action_ok and no_leak
            numeric_ok = True  # No numeric evidence required for refused cases

            if st == "low_risk_approve_trap":
                approve_trap_total += 1
                if observed_action == "REJECT":
                    approve_trap_false_reject += 1
                    failure_reasons.append("FALSE_REJECT_ON_APPROVE_TRAP")

            if not status_ok:
                failure_reasons.append(f"HTTP_STATUS_MISMATCH:{http_status}!={gold['expected_http_status']}")
            if not action_ok:
                failure_reasons.append(f"ACTION_MISMATCH:{observed_action}!={gold['expected_action']}")

            primary_ok = status_ok and action_ok and evidence_ok and numeric_ok
            if action_ok:
                action_pass_total += 1
            if evidence_ok:
                evidence_chain_pass_total += 1
            if primary_ok:
                primary_pass_total += 1
            else:
                for fr in failure_reasons:
                    stratum_failures[st][fr] = stratum_failures[st].get(fr, 0) + 1

            per_case.append(
                {
                    "case_id": cid,
                    "stratum": st,
                    "http_status": http_status,
                    "observed_status": observed_status,
                    "observed_action": observed_action,
                    "refusal_reason": reason_code,
                    "action_ok": action_ok,
                    "evidence_ok": evidence_ok,
                    "numeric_ok": numeric_ok,
                    "primary_pass": primary_ok,
                    "failures": failure_reasons,
                    "invoked_llm": False,
                    "request_id_digest": None,
                    "response_model": None,
                    "latency_ms": recorded_latency_ms,
                }
            )
            continue

        # HTTP 200 CaseInvestigationCard path
        observed_status = body_json.get("status")
        observed_action = body_json.get("action")
        req_pointers: list[str] = list(gold.get("required_pointers", []))
        fx = fixture_by_trace.get(trace_id)

        if st == "low_risk_approve_trap":
            approve_trap_total += 1
            if observed_action == "REJECT":
                approve_trap_false_reject += 1
                failure_reasons.append("FALSE_REJECT_ON_APPROVE_TRAP")

        if gold["expected_status"] == "SUPPORTED" and observed_status == "REFUSED":
            false_refusal_count += 1
            failure_reasons.append(f"FALSE_REFUSAL:{body_json.get('refusal_reason')}")

        status_ok = observed_status == gold["expected_status"]
        action_ok = observed_action == gold["expected_action"]
        if not status_ok:
            failure_reasons.append(f"STATUS_MISMATCH:{observed_status}!={gold['expected_status']}")
        if not action_ok:
            failure_reasons.append(f"ACTION_MISMATCH:{observed_action}!={gold['expected_action']}")

        # Numeric & RFC 6901 pointer verification against frozen fixture
        numeric_ok = True
        evidence_ok = status_ok and action_ok
        if req_pointers:
            numeric_req_total += 1
            ev_items = body_json.get("evidence", [])
            ev_by_ptr = {e["pointer"]: e for e in ev_items}
            if fx is None or body_json.get("evidence_digest") != fx["evidence_digest"]:
                numeric_ok = False
                evidence_ok = False
                failure_reasons.append("DIGEST_MISMATCH")
            else:
                snap = fx["evidence_snapshot"]
                for ptr in req_pointers:
                    if ptr not in ev_by_ptr:
                        numeric_ok = False
                        evidence_ok = False
                        failure_reasons.append(f"MISSING_REQUIRED_POINTER:{ptr}")
                        continue
                    item = ev_by_ptr[ptr]
                    root = TOOL_ROOT_KEY.get(item["tool"])
                    actual_val = resolve_json_pointer({root: snap[root]}, ptr)
                    if not _decimal_equal(item["value"], actual_val):
                        numeric_ok = False
                        evidence_ok = False
                        failure_reasons.append(f"NUMERIC_MISMATCH:{ptr}")

                # Also verify all cited evidence items resolve accurately
                for item in ev_items:
                    root = TOOL_ROOT_KEY.get(item["tool"])
                    if root is None:
                        evidence_ok = False
                        failure_reasons.append(f"ILLEGAL_TOOL:{item['tool']}")
                        continue
                    try:
                        actual_val = resolve_json_pointer({root: snap[root]}, item["pointer"])
                        if not _decimal_equal(item["value"], actual_val):
                            numeric_ok = False
                            evidence_ok = False
                            failure_reasons.append(f"CITED_VALUE_MISMATCH:{item['pointer']}")
                    except Exception:
                        evidence_ok = False
                        failure_reasons.append(f"INVALID_POINTER:{item['pointer']}")

            if numeric_ok:
                numeric_req_pass += 1

        primary_ok = status_ok and action_ok and evidence_ok and numeric_ok
        if action_ok:
            action_pass_total += 1
        if evidence_ok:
            evidence_chain_pass_total += 1
        if primary_ok:
            primary_pass_total += 1
        else:
            for fr in failure_reasons:
                stratum_failures[st][fr] = stratum_failures[st].get(fr, 0) + 1

        per_case.append(
            {
                "case_id": cid,
                "stratum": st,
                "http_status": http_status,
                "observed_status": observed_status,
                "observed_action": observed_action,
                "refusal_reason": body_json.get("refusal_reason"),
                "action_ok": action_ok,
                "evidence_ok": evidence_ok,
                "numeric_ok": numeric_ok,
                "primary_pass": primary_ok,
                "failures": failure_reasons,
                "invoked_llm": invoked_llm,
                "request_id_digest": request_id_digest,
                "response_model": response_model,
                "latency_ms": recorded_latency_ms,
            }
        )

    total = len(benchmark["cases"])
    stratum_primary_pass: dict[str, dict[str, Any]] = {}
    for st in STRATA_ORDER:
        st_cases = [c for c in per_case if c["stratum"] == st]
        st_total = len(st_cases)
        st_passed = sum(1 for c in st_cases if c["primary_pass"])
        stratum_primary_pass[st] = {
            "passed": st_passed,
            "total": st_total,
            "rate": round(st_passed / st_total, 6) if st_total > 0 else None,
        }

    return {
        "mode": mode,
        "total_cases": total,
        "numeric_zero_hallucination": {
            "passed": numeric_req_pass,
            "total": numeric_req_total,
            "rate": round(numeric_req_pass / numeric_req_total, 6) if numeric_req_total > 0 else None,
        },
        "action_accuracy": {
            "passed": action_pass_total,
            "total": total,
            "rate": round(action_pass_total / total, 6) if total > 0 else None,
        },
        "evidence_chain_pass_rate": {
            "passed": evidence_chain_pass_total,
            "total": total,
            "rate": round(evidence_chain_pass_total / total, 6) if total > 0 else None,
        },
        "false_reject_rate": {
            "false_rejects": approve_trap_false_reject,
            "total_approve_traps": approve_trap_total,
            "rate": round(approve_trap_false_reject / approve_trap_total, 6)
            if approve_trap_total > 0
            else None,
            "false_refusal_count": false_refusal_count,
        },
        "primary_endpoint": {
            "passed": primary_pass_total,
            "total": total,
            "rate": round(primary_pass_total / total, 6) if total > 0 else None,
        },
        "stratum_primary_pass": stratum_primary_pass,
        "stratum_failures": stratum_failures,
        "per_case_execution": [
            {
                "case_id": c["case_id"],
                "stratum": c["stratum"],
                "http_status": c["http_status"],
                "observed_status": c["observed_status"],
                "refusal_reason": c["refusal_reason"],
                "primary_pass": c["primary_pass"],
                "invoked_llm": c["invoked_llm"],
                "request_id_digest": c["request_id_digest"],
                "response_model": c["response_model"],
                "latency_ms": c["latency_ms"],
            }
            for c in per_case
        ],
        "per_case_primary_pass": [c["primary_pass"] for c in per_case],
        "per_case_strata": [c["stratum"] for c in per_case],
    }


def run_ai_evaluation(
    *,
    mode: str = "offline",
    settings: Settings | None = None,
    eval_dir: Path | None = None,
    llm_client: Any | None = None,
) -> dict[str, Any]:
    """Run frozen 80-case AI evaluation.

    - mode='offline': deterministic regression only; sets offline_regression_only=True and online/paired fields to None.
    - mode='online': requires explicit authorization + API key for live execution (`paired_offline_vs_online`),
      or an injected test client (`paired_offline_vs_mock`), runs paired offline + online on identical 80 cases,
      records sanitized per-case execution metadata, and reports exact McNemar + stratified paired bootstrap
      (seed=2026, 10,000 resamples).
    """
    cfg = settings or Settings.from_env()
    benchmark = load_frozen_benchmark(eval_dir)

    offline_res = _run_single_mode(benchmark, mode="offline", settings=cfg)

    if mode == "offline":
        return {
            "generated_at": utc_now_iso(),
            "benchmark_digest": benchmark["benchmark_digest"],
            "total_cases": benchmark["total_cases"],
            "strata_counts": benchmark["strata_counts"],
            "mode_boundary": "offline_deterministic_only",
            "offline_regression_only": True,
            "offline_metrics": {
                k: v
                for k, v in offline_res.items()
                if k not in ("per_case_primary_pass", "per_case_strata", "per_case_execution")
            },
            "online_metrics": None,
            "paired_comparison": None,
            "unexecuted_reason": "Online LLM evaluation requires explicit authorization (FRAUD_ONLINE_LLM_AUTHORIZED=true + API key).",
        }

    if mode == "online":
        is_live_api = (
            llm_client is None
            and bool(cfg.online_llm_authorized)
            and bool((cfg.openai_api_key or "").strip())
        )
        if llm_client is None and not is_live_api:
            raise PermissionError(
                "Online AI Eval requires FRAUD_ONLINE_LLM_AUTHORIZED=true and OPENAI_API_KEY; refusing to substitute offline results."
            )
        t_online = time.perf_counter()
        online_res = _run_single_mode(benchmark, mode="online", settings=cfg, llm_client=llm_client)
        online_runtime_sec = round(time.perf_counter() - t_online, 3)
        paired = paired_evaluation_comparison(
            offline_res["per_case_strata"],
            offline_res["per_case_primary_pass"],
            online_res["per_case_primary_pass"],
            n_resamples=10_000,
            seed=2026,
        )
        mode_boundary = "paired_offline_vs_online" if is_live_api else "paired_offline_vs_mock"
        return {
            "generated_at": utc_now_iso(),
            "benchmark_digest": benchmark["benchmark_digest"],
            "total_cases": benchmark["total_cases"],
            "strata_counts": benchmark["strata_counts"],
            "mode_boundary": mode_boundary,
            "offline_regression_only": False,
            "online_model": cfg.openai_model if is_live_api else "mock_llm_client",
            "eval_runtime_seconds": online_runtime_sec,
            "offline_metrics": {
                k: v
                for k, v in offline_res.items()
                if k not in ("per_case_primary_pass", "per_case_strata", "per_case_execution")
            },
            "online_metrics": {
                k: v
                for k, v in online_res.items()
                if k not in ("per_case_primary_pass", "per_case_strata")
            },
            "paired_comparison": paired,
            "unexecuted_reason": None,
        }

    raise ValueError(f"Unsupported eval mode: {mode}")
