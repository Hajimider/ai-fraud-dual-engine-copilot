"""Four read-only evidence tools strictly bound to a single frozen decision snapshot.

Root keys:
- get_decision         -> {"decision": {...}}
- get_rule_facts       -> {"rules": {...}}
- get_feature_snapshot -> {"features": {...}}
- get_contributions    -> {"contributions": {...}}

No tool accepts another transaction_id, arbitrary SQL, or decision mutation commands.
"""

from __future__ import annotations

import copy
from typing import Any

ALLOWED_TOOLS: tuple[str, ...] = (
    "get_decision",
    "get_rule_facts",
    "get_feature_snapshot",
    "get_contributions",
)

TOOL_ROOT_KEY: dict[str, str] = {
    "get_decision": "decision",
    "get_rule_facts": "rules",
    "get_feature_snapshot": "features",
    "get_contributions": "contributions",
}

OPENAI_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_decision",
            "description": "Read frozen decision metadata (action, calibrated_pd, risk_score, q_score, tau, amount, as-of timestamp) for the bound case.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_rule_facts",
            "description": "Read frozen triggered hard and soft rules (R01-R11) and rule hit counts for the bound case.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_feature_snapshot",
            "description": "Read frozen point-in-time whitelisted entity velocity and maturity features for the bound case.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_contributions",
            "description": "Read frozen SHAP TreeExplainer top-3 raw-margin contributions and base_value for the bound case.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
]


class CaseEvidenceToolset:
    """Read-only evidence toolset bound to a single frozen case audit record."""

    def __init__(self, case_record: dict[str, Any]) -> None:
        self._trace_id: str = str(case_record["trace_id"])
        self._evidence_digest: str = str(case_record["evidence_digest"])
        self._feature_asof: int = int(case_record["feature_asof"])
        self._action: str = str(case_record["action"])

        snap = case_record["evidence_snapshot"]
        self._decision_payload: dict[str, Any] = {
            "decision": copy.deepcopy(snap["decision"]),
        }
        self._rules_payload: dict[str, Any] = {
            "rules": copy.deepcopy(snap["rules"]),
        }
        self._features_payload: dict[str, Any] = {
            "features": copy.deepcopy(snap["features"]),
        }
        self._contributions_payload: dict[str, Any] = {
            "contributions": copy.deepcopy(snap["contributions"]),
        }
        self._call_log: list[str] = []

    @property
    def trace_id(self) -> str:
        return self._trace_id

    @property
    def evidence_digest(self) -> str:
        return self._evidence_digest

    @property
    def feature_asof(self) -> int:
        return self._feature_asof

    @property
    def action(self) -> str:
        return self._action

    @property
    def call_log(self) -> list[str]:
        return list(self._call_log)

    def get_decision(self) -> dict[str, Any]:
        self._call_log.append("get_decision")
        return copy.deepcopy(self._decision_payload)

    def get_rule_facts(self) -> dict[str, Any]:
        self._call_log.append("get_rule_facts")
        return copy.deepcopy(self._rules_payload)

    def get_feature_snapshot(self) -> dict[str, Any]:
        self._call_log.append("get_feature_snapshot")
        return copy.deepcopy(self._features_payload)

    def get_contributions(self) -> dict[str, Any]:
        self._call_log.append("get_contributions")
        return copy.deepcopy(self._contributions_payload)

    def invoke(self, tool_name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        if tool_name not in ALLOWED_TOOLS:
            raise ValueError(f"Disallowed evidence tool: {tool_name}")
        if arguments:
            raise ValueError(
                f"Evidence tool '{tool_name}' accepts no arguments; forbidden args={list(arguments.keys())}"
            )
        return getattr(self, tool_name)()

    def all_frozen_responses(self) -> dict[str, dict[str, Any]]:
        return {
            "get_decision": copy.deepcopy(self._decision_payload),
            "get_rule_facts": copy.deepcopy(self._rules_payload),
            "get_feature_snapshot": copy.deepcopy(self._features_payload),
            "get_contributions": copy.deepcopy(self._contributions_payload),
        }
