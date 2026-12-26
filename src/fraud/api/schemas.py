"""Strict Pydantic v2 request/response schemas (forbidding labels, unknown fields, and non-finite numbers)."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_id: int = Field(..., ge=0)
    transaction_dt: int = Field(..., ge=0)
    transaction_amt: float = Field(..., ge=0.0)
    card1: str | int | float | None = None
    p_emaildomain: str | None = None
    device_info: str | None = None
    addr1: str | int | float | None = None

    @field_validator("transaction_id", "transaction_dt", mode="before")
    @classmethod
    def _reject_bool_int(cls, v):
        if isinstance(v, bool):
            raise ValueError("Boolean is not valid for integer field")
        return v

    @field_validator("transaction_amt")
    @classmethod
    def _validate_finite_amount(cls, v: float) -> float:
        if isinstance(v, bool) or not math.isfinite(v) or v < 0.0:
            raise ValueError("transaction_amt must be finite and non-negative")
        return float(v)

    @field_validator("card1", "addr1")
    @classmethod
    def _validate_numeric_entity(cls, v):
        if isinstance(v, bool):
            raise ValueError("Boolean is not valid for entity identifier")
        if isinstance(v, float) and not math.isfinite(v):
            raise ValueError("Entity value must be finite")
        return v


class ShapContributionItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature: str
    contribution: float
    feature_value: float
    direction: Literal["increases_risk", "decreases_risk"]
    unit: Literal["log_odds"] = "log_odds"


class ScoreResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trace_id: str
    risk_score: float = Field(..., ge=0.0, le=1.0)
    calibrated_pd: float = Field(..., ge=0.0, le=1.0)
    rules_hit: list[str]
    shap_top3: list[ShapContributionItem]
    action: Literal["APPROVE", "REVIEW", "REJECT"]
    policy_version: str


class InvestigateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trace_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1, max_length=1000)
    mode: Literal["offline", "online"] = "offline"
