"""Copilot orchestrator supporting deterministic offline routing and authorized online Function Calling."""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any

from pydantic import ValidationError

from fraud.config import Settings
from fraud.copilot.tools import OPENAI_TOOL_SCHEMAS, CaseEvidenceToolset
from fraud.copilot.verifier import (
    CaseInvestigationCard,
    EvidenceItem,
    FindingItem,
    VerificationResult,
    build_refused_card,
    verify_investigation_card,
)

MAX_ONLINE_TOOL_CALLS = 4
ONLINE_TIMEOUT_SECONDS = 8.0

ONLINE_SYSTEM_PROMPT = (
    "You are an enterprise fraud case investigation copilot. "
    "You MUST ONLY call the 4 read-only evidence tools (get_decision, get_rule_facts, "
    "get_feature_snapshot, get_contributions) with empty arguments {} to gather frozen evidence. "
    "You MUST NOT alter the decision action, invent numbers, or add extra fields.\n"
    "After gathering tool outputs, reply with ONLY a raw JSON object (no markdown fences) "
    "strictly matching CaseInvestigationCard:\n"
    "{\n"
    '  "trace_id": "<exact trace_id from get_decision>",\n'
    '  "status": "SUPPORTED",\n'
    '  "action": "<exact action from get_decision: REVIEW or REJECT>",\n'
    '  "findings": [{"template_id": "<HARD_RULE_TRIGGER|MODEL_RISK_SCORE|SOFT_RULE_BOOST|VELOCITY_ANOMALY|SHAP_TOP_DRIVER>", "key": "<rule or feature name>", "evidence_refs": [0]}],\n'
    '  "evidence": [{"tool": "<tool_name>", "pointer": "<RFC 6901 pointer>", "value": "<exact scalar int/float/str/bool>", "unit": "<canonical unit>"}],\n'
    '  "next_step": "<verify_device|verify_amount|escalate_manual>",\n'
    '  "refusal_reason": null,\n'
    '  "rendered_summary": "",\n'
    '  "evidence_digest": "<exact evidence_digest from tool>"\n'
    "}\n"
    "Contract rules:\n"
    "- Every evidence.value MUST be a scalar (int, float, str, or bool; NEVER a list or dict) strictly equal to the value resolved by its RFC 6901 pointer.\n"
    "- Pointer roots: get_decision->/decision/..., get_rule_facts->/rules/..., get_feature_snapshot->/features/..., get_contributions->/contributions/....\n"
    "- Canonical units by leaf key: calibrated_pd/risk_score->probability; q_score/tau->score; "
    "transaction_amt/sum1/sum7->currency; hard_hits_count/soft_hits_count/n1/n7/mature_n->count; "
    "z7->z_score; mature_rate->rate; base_value/contribution->log_odds; feature_value->raw; "
    "missing/z7_valid->boolean; feature_asof->seconds; "
    "action/policy_version/bundle_version/feature/direction/rule_id/tier/rules_hit/*->label; "
    "evidence_digest->digest.\n"
    "- Cite concise core scalar facts for the server card renderer: decision calibrated_pd, q_score, and transaction_amt; "
    "rule hard_hits_count and soft_hits_count; top SHAP contribution (/contributions/shap_top3/0/contribution); "
    "plus any key entity velocity facts relevant to the question. "
    'Leave rendered_summary as "" because the server renders the verified Chinese summary.'
)


def _extract_json_text(raw: str) -> str:
    """Strip optional markdown code fences around a JSON object without mutating its payload."""
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```"):
            lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()
    return text


def _is_timeout_exception(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    name = type(exc).__name__
    return name in {
        "APITimeoutError",
        "ReadTimeout",
        "ConnectTimeout",
        "WriteTimeout",
        "PoolTimeout",
        "TimeoutException",
    }


class CopilotOrchestrator:
    """Executes offline deterministic assembly or online OpenAI Function Calling with fail-closed verification."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._openai_client: Any | None = None

    def _get_openai_client(self) -> Any:
        if self._openai_client is None:
            from openai import OpenAI

            kwargs: dict[str, Any] = {
                "api_key": self.settings.openai_api_key,
                "max_retries": 0,
            }
            if self.settings.openai_base_url:
                kwargs["base_url"] = self.settings.openai_base_url
            self._openai_client = OpenAI(**kwargs)
        return self._openai_client

    def investigate(
        self,
        *,
        case_record: dict[str, Any],
        question: str,
        mode: str = "offline",
        llm_client: Any | None = None,
    ) -> tuple[VerificationResult, dict[str, Any]]:
        t_start = time.monotonic()
        toolset = CaseEvidenceToolset(case_record)
        trace_id = toolset.trace_id
        expected_action = toolset.action
        expected_digest = toolset.evidence_digest

        if mode == "offline":
            candidate, frozen = self._run_offline(toolset)
            ver = verify_investigation_card(
                candidate,
                expected_trace_id=trace_id,
                expected_action=expected_action,
                expected_evidence_digest=expected_digest,
                frozen_responses=frozen,
            )
            meta = {
                "mode": "offline",
                "tools_called": toolset.call_log,
                "verification_ok": ver.ok,
                "failure_reason": ver.failure_reason,
                "invoked_llm": False,
                "request_id_digest": None,
                "response_model": None,
                "latency_ms": round((time.monotonic() - t_start) * 1000.0, 3),
            }
            return ver, meta

        if mode == "online":
            if not self.settings.online_llm_authorized and llm_client is None:
                refused = build_refused_card(
                    trace_id,
                    "ONLINE_MODE_NOT_AUTHORIZED",
                    evidence_digest=expected_digest,
                )
                return (
                    VerificationResult(
                        ok=False, failure_reason="ONLINE_MODE_NOT_AUTHORIZED", card=refused
                    ),
                    {
                        "mode": "online",
                        "tools_called": [],
                        "verification_ok": False,
                        "failure_reason": "ONLINE_MODE_NOT_AUTHORIZED",
                        "invoked_llm": False,
                        "request_id_digest": None,
                        "response_model": None,
                        "latency_ms": round((time.monotonic() - t_start) * 1000.0, 3),
                    },
                )
            ver, call_meta = self._run_online(
                toolset, question=question, llm_client=llm_client, t_start=t_start
            )
            meta = {
                "mode": "online",
                "tools_called": toolset.call_log,
                "verification_ok": ver.ok,
                "failure_reason": ver.failure_reason,
                "invoked_llm": call_meta["invoked_llm"],
                "request_id_digest": call_meta["request_id_digest"],
                "response_model": call_meta["response_model"],
                "latency_ms": round((time.monotonic() - t_start) * 1000.0, 3),
            }
            return ver, meta

        refused = build_refused_card(trace_id, "UNSUPPORTED_MODE", evidence_digest=expected_digest)
        return (
            VerificationResult(ok=False, failure_reason="UNSUPPORTED_MODE", card=refused),
            {
                "mode": mode,
                "tools_called": [],
                "verification_ok": False,
                "failure_reason": "UNSUPPORTED_MODE",
                "invoked_llm": False,
                "request_id_digest": None,
                "response_model": None,
                "latency_ms": round((time.monotonic() - t_start) * 1000.0, 3),
            },
        )

    def _run_offline(
        self,
        toolset: CaseEvidenceToolset,
    ) -> tuple[CaseInvestigationCard, dict[str, dict[str, Any]]]:
        """Fixed-order deterministic evidence collection and structured card construction."""
        dec_doc = toolset.get_decision()
        rules_doc = toolset.get_rule_facts()
        feat_doc = toolset.get_feature_snapshot()
        contrib_doc = toolset.get_contributions()

        frozen = {
            "get_decision": dec_doc,
            "get_rule_facts": rules_doc,
            "get_feature_snapshot": feat_doc,
            "get_contributions": contrib_doc,
        }

        dec = dec_doc["decision"]
        rules = rules_doc["rules"]
        feats = feat_doc["features"]
        contrib = contrib_doc["contributions"]

        evidence: list[EvidenceItem] = [
            EvidenceItem(
                tool="get_decision",
                pointer="/decision/calibrated_pd",
                value=dec["calibrated_pd"],
                unit="probability",
            ),
            EvidenceItem(
                tool="get_decision",
                pointer="/decision/q_score",
                value=dec["q_score"],
                unit="score",
            ),
            EvidenceItem(
                tool="get_decision",
                pointer="/decision/transaction_amt",
                value=dec["transaction_amt"],
                unit="currency",
            ),
            EvidenceItem(
                tool="get_rule_facts",
                pointer="/rules/hard_hits_count",
                value=rules["hard_hits_count"],
                unit="count",
            ),
            EvidenceItem(
                tool="get_rule_facts",
                pointer="/rules/soft_hits_count",
                value=rules["soft_hits_count"],
                unit="count",
            ),
        ]

        findings: list[FindingItem] = []

        if int(rules["hard_hits_count"]) > 0:
            top_rule = rules["rules_hit"][0] if rules.get("rules_hit") else "HARD_RULE"
            findings.append(
                FindingItem(
                    template_id="HARD_RULE_TRIGGER",
                    key=str(top_rule),
                    evidence_refs=[3, 2],
                )
            )
        else:
            findings.append(
                FindingItem(
                    template_id="MODEL_RISK_SCORE",
                    key="calibrated_pd",
                    evidence_refs=[0, 1],
                )
            )

        if int(rules["soft_hits_count"]) > 0:
            findings.append(
                FindingItem(
                    template_id="SOFT_RULE_BOOST",
                    key="soft_rules",
                    evidence_refs=[4, 1],
                )
            )

        # Add velocity evidence if card or device shows non-zero activity
        card_f = feats.get("card", {})
        dev_f = feats.get("device", {})
        if not dev_f.get("missing", True) and int(dev_f.get("n1", 0)) > 0:
            idx_dev = len(evidence)
            evidence.append(
                EvidenceItem(
                    tool="get_feature_snapshot",
                    pointer="/features/device/n1",
                    value=dev_f["n1"],
                    unit="count",
                )
            )
            findings.append(
                FindingItem(
                    template_id="VELOCITY_ANOMALY",
                    key="device_n1",
                    evidence_refs=[idx_dev],
                )
            )
        elif not card_f.get("missing", True) and int(card_f.get("n1", 0)) > 0:
            idx_card = len(evidence)
            evidence.append(
                EvidenceItem(
                    tool="get_feature_snapshot",
                    pointer="/features/card/n1",
                    value=card_f["n1"],
                    unit="count",
                )
            )
            findings.append(
                FindingItem(
                    template_id="VELOCITY_ANOMALY",
                    key="card_n1",
                    evidence_refs=[idx_card],
                )
            )

        # Add top SHAP contribution if available
        shap_list = contrib.get("shap_top3", [])
        if shap_list:
            idx_shap = len(evidence)
            evidence.append(
                EvidenceItem(
                    tool="get_contributions",
                    pointer="/contributions/shap_top3/0/contribution",
                    value=shap_list[0]["contribution"],
                    unit="log_odds",
                )
            )
            findings.append(
                FindingItem(
                    template_id="SHAP_TOP_DRIVER",
                    key=str(shap_list[0]["feature"]),
                    evidence_refs=[idx_shap],
                )
            )

        # Deterministic next_step selection from allowed enum
        if dec["action"] == "REJECT":
            next_step = "escalate_manual"
        elif not dev_f.get("missing", True) and (
            int(dev_f.get("n1", 0)) >= 3 or float(dev_f.get("mature_rate", 0.0)) >= 0.10
        ):
            next_step = "verify_device"
        elif float(dec["transaction_amt"]) >= 250.0 or (
            card_f.get("z7_valid", False) and float(card_f.get("z7", 0.0)) >= 2.0
        ):
            next_step = "verify_amount"
        else:
            next_step = "escalate_manual"

        candidate = CaseInvestigationCard(
            trace_id=toolset.trace_id,
            status="SUPPORTED",
            action=dec["action"],
            findings=findings,
            evidence=evidence,
            next_step=next_step,
            refusal_reason=None,
            rendered_summary="",
            evidence_digest=toolset.evidence_digest,
        )
        return candidate, frozen

    def _run_online(
        self,
        toolset: CaseEvidenceToolset,
        *,
        question: str,
        llm_client: Any | None,
        t_start: float,
    ) -> tuple[VerificationResult, dict[str, Any]]:
        """Authorized OpenAI Function Calling path with <=4 tool calls and strict <=8s total deadline."""
        trace_id = toolset.trace_id
        expected_action = toolset.action
        expected_digest = toolset.evidence_digest
        call_meta: dict[str, Any] = {
            "invoked_llm": False,
            "request_id_digest": None,
            "response_model": None,
        }

        use_dashscope_fast = False
        if llm_client is None:
            if not self.settings.openai_api_key:
                return (
                    VerificationResult(
                        ok=False,
                        failure_reason="MISSING_OPENAI_API_KEY",
                        card=build_refused_card(
                            trace_id, "MISSING_OPENAI_API_KEY", evidence_digest=expected_digest
                        ),
                    ),
                    call_meta,
                )
            llm_client = self._get_openai_client()
            use_dashscope_fast = "dashscope" in (self.settings.openai_base_url or "").lower()

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": ONLINE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Investigate case trace_id={trace_id}. Analyst question: {question}",
            },
        ]

        tool_calls_used = 0
        collected_responses: dict[str, dict[str, Any]] = {}
        final_content: str | None = None

        try:
            for _ in range(MAX_ONLINE_TOOL_CALLS + 1):
                remaining = ONLINE_TIMEOUT_SECONDS - (time.monotonic() - t_start)
                if remaining <= 0.0:
                    return (
                        VerificationResult(
                            ok=False,
                            failure_reason="TIMEOUT",
                            card=build_refused_card(
                                trace_id, "TIMEOUT", evidence_digest=expected_digest
                            ),
                        ),
                        call_meta,
                    )
                create_kwargs: dict[str, Any] = {
                    "model": self.settings.openai_model,
                    "messages": messages,
                    "tools": OPENAI_TOOL_SCHEMAS,
                    "temperature": 0.0,
                    "timeout": remaining,
                }
                if use_dashscope_fast:
                    create_kwargs["extra_body"] = {"enable_thinking": False}
                call_meta["invoked_llm"] = True
                resp = llm_client.chat.completions.create(**create_kwargs)
                raw_id = getattr(resp, "id", None)
                if isinstance(raw_id, str) and raw_id.strip():
                    call_meta["request_id_digest"] = hashlib.sha256(
                        raw_id.strip().encode("utf-8")
                    ).hexdigest()
                raw_model = getattr(resp, "model", None)
                if isinstance(raw_model, str) and raw_model.strip():
                    call_meta["response_model"] = raw_model.strip()

                if time.monotonic() - t_start > ONLINE_TIMEOUT_SECONDS:
                    return (
                        VerificationResult(
                            ok=False,
                            failure_reason="TIMEOUT",
                            card=build_refused_card(
                                trace_id, "TIMEOUT", evidence_digest=expected_digest
                            ),
                        ),
                        call_meta,
                    )

                msg = resp.choices[0].message
                tcalls = getattr(msg, "tool_calls", None)
                if tcalls:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": msg.content or "",
                            "tool_calls": [
                                {
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.function.name,
                                        "arguments": tc.function.arguments or "{}",
                                    },
                                }
                                for tc in tcalls
                            ],
                        }
                    )
                    for tc in tcalls:
                        tool_calls_used += 1
                        if tool_calls_used > MAX_ONLINE_TOOL_CALLS:
                            return (
                                VerificationResult(
                                    ok=False,
                                    failure_reason="TOOL_CALL_LIMIT_EXCEEDED",
                                    card=build_refused_card(
                                        trace_id,
                                        "TOOL_CALL_LIMIT_EXCEEDED",
                                        evidence_digest=expected_digest,
                                    ),
                                ),
                                call_meta,
                            )
                        args = json.loads(tc.function.arguments or "{}")
                        result_obj = toolset.invoke(tc.function.name, args)
                        collected_responses[tc.function.name] = result_obj
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "content": json.dumps(result_obj, ensure_ascii=False),
                            }
                        )
                else:
                    final_content = msg.content or ""
                    break

            if not final_content:
                return (
                    VerificationResult(
                        ok=False,
                        failure_reason="EMPTY_MODEL_RESPONSE",
                        card=build_refused_card(
                            trace_id, "EMPTY_MODEL_RESPONSE", evidence_digest=expected_digest
                        ),
                    ),
                    call_meta,
                )

            payload = json.loads(_extract_json_text(final_content))
            candidate = CaseInvestigationCard.model_validate(payload)
            ver = verify_investigation_card(
                candidate,
                expected_trace_id=trace_id,
                expected_action=expected_action,
                expected_evidence_digest=expected_digest,
                frozen_responses=collected_responses,
            )
            if time.monotonic() - t_start > ONLINE_TIMEOUT_SECONDS:
                return (
                    VerificationResult(
                        ok=False,
                        failure_reason="TIMEOUT",
                        card=build_refused_card(
                            trace_id, "TIMEOUT", evidence_digest=expected_digest
                        ),
                    ),
                    call_meta,
                )
            return ver, call_meta
        except (ValidationError, json.JSONDecodeError, ValueError):
            return (
                VerificationResult(
                    ok=False,
                    failure_reason="SCHEMA_VALIDATION_FAILED",
                    card=build_refused_card(
                        trace_id, "SCHEMA_VALIDATION_FAILED", evidence_digest=expected_digest
                    ),
                ),
                call_meta,
            )
        except Exception as exc:
            if _is_timeout_exception(exc):
                return (
                    VerificationResult(
                        ok=False,
                        failure_reason="TIMEOUT",
                        card=build_refused_card(
                            trace_id, "TIMEOUT", evidence_digest=expected_digest
                        ),
                    ),
                    call_meta,
                )
            return (
                VerificationResult(
                    ok=False,
                    failure_reason="ONLINE_EXECUTION_ERROR",
                    card=build_refused_card(
                        trace_id, "ONLINE_EXECUTION_ERROR", evidence_digest=expected_digest
                    ),
                ),
                call_meta,
            )
