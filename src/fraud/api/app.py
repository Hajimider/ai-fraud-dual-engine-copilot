"""FastAPI application exposing /healthz, /v1/risk/score, /v1/copilot/investigate, and static portal."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from fraud.api.schemas import InvestigateRequest, ScoreRequest, ScoreResponse
from fraud.config import Settings, sha256_json
from fraud.copilot.engine import CopilotOrchestrator
from fraud.copilot.verifier import CaseInvestigationCard
from fraud.features.entities import EntityHasher
from fraud.features.replay import OnlineFeatureComputer
from fraud.models.bundle import ModelBundle
from fraud.models.calibration import sigmoid
from fraud.models.trainer import predict_lgb_raw_margin
from fraud.policy.rules import evaluate_single_policy
from fraud.store.repository import (
    AuditPersistenceError,
    AuditRecord,
    IdempotencyConflictError,
    InMemoryRiskRepository,
    LateEventError,
    RiskRepository,
)


def _extract_auth_context(
    authorization: str | None,
    settings: Settings,
) -> dict[str, Any] | None:
    if not authorization:
        return None
    parts = authorization.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    principal = settings.api_tokens.get(token)
    if principal is None:
        return None
    return {
        "role": str(principal.get("role", "")),
        "scopes": set(principal.get("scopes", [])),
    }


def create_app(
    *,
    settings: Settings | None = None,
    repository: RiskRepository | None = None,
    bundle: ModelBundle | None = None,
    portal_dir: Path | None = None,
    llm_client: Any | None = None,
) -> FastAPI:
    cfg = settings or Settings.from_env()
    repo = repository or InMemoryRiskRepository()
    hasher = EntityHasher(cfg.hash_secret)
    orchestrator = CopilotOrchestrator(cfg)

    app = FastAPI(
        title="AI Fraud Dual-Engine & Case Copilot API",
        version="1.0.0",
    )
    app.state.settings = cfg
    app.state.repository = repo
    app.state.bundle = bundle
    app.state.hasher = hasher
    app.state.orchestrator = orchestrator
    app.state.llm_client = llm_client

    @app.get("/healthz")
    def healthz() -> JSONResponse:
        current_bundle: ModelBundle | None = app.state.bundle
        try:
            db_health = repo.health_check()
        except Exception:
            return JSONResponse(
                status_code=503,
                content={"status": "unhealthy", "reason": "database_unreachable"},
            )

        if not db_health.get("connected") or not db_health.get("migration_version"):
            return JSONResponse(
                status_code=503,
                content={"status": "unhealthy", "reason": "migrations_incomplete"},
            )
        if current_bundle is None:
            return JSONResponse(
                status_code=503,
                content={"status": "unhealthy", "reason": "model_bundle_not_loaded"},
            )

        return JSONResponse(
            status_code=200,
            content={
                "status": "ok",
                "backend": db_health["backend"],
                "migration_version": db_health["migration_version"],
                "bundle_version": current_bundle.bundle_version,
                "policy_version": current_bundle.policy_version,
                "mode": current_bundle.mode,
                "sealed_ts": db_health["sealed_ts"],
                "pending_ts": db_health["pending_ts"],
            },
        )

    @app.post("/v1/risk/score", response_model=ScoreResponse)
    def score_transaction(req: ScoreRequest) -> ScoreResponse:
        req_start = time.perf_counter()
        request_id = f"req-{uuid.uuid4().hex[:12]}"
        current_bundle: ModelBundle | None = app.state.bundle
        if current_bundle is None:
            repo.log_request(
                request_id=request_id,
                endpoint="/v1/risk/score",
                transaction_id=req.transaction_id,
                trace_id=None,
                request_digest=None,
                http_status=503,
                outcome="bundle_not_loaded",
                latency_ms=(time.perf_counter() - req_start) * 1000.0,
            )
            raise HTTPException(status_code=503, detail="MODEL_BUNDLE_NOT_LOADED")

        entity_keys = {
            "card": hasher.hash_value("card", req.card1),
            "email": hasher.hash_value("email", req.p_emaildomain),
            "device": hasher.hash_value("device", req.device_info),
            "addr": hasher.hash_value("addr", req.addr1),
        }

        request_digest = sha256_json(
            {
                "transaction_id": req.transaction_id,
                "transaction_dt": req.transaction_dt,
                "transaction_amt": round(float(req.transaction_amt), 6),
                "entity_keys": entity_keys,
            }
        )

        def _score_from_profiles(profiles) -> AuditRecord:
            vec, feat_dict = OnlineFeatureComputer.build_feature_vector(
                req.transaction_dt, req.transaction_amt, profiles
            )
            X_one = vec.reshape(1, -1)
            raw_margin = float(predict_lgb_raw_margin(current_bundle.lgb_model, X_one)[0])
            risk_score = float(np.clip(float(sigmoid(raw_margin)), 0.0, 1.0))
            calibrated_pd = float(
                np.clip(float(current_bundle.lgb_calibrator.predict_proba(raw_margin)), 0.0, 1.0)
            )

            pol_res = evaluate_single_policy(
                feat_dict, calibrated_pd, current_bundle.policy_config
            )
            shap_res = current_bundle.shap_explainer.explain_single(vec, top_k=3)

            trace_id = f"trc-{uuid.uuid4().hex[:16]}"
            sanitized_feats = OnlineFeatureComputer.build_sanitized_feature_snapshot(
                req.transaction_dt, req.transaction_amt, feat_dict
            )

            base_snapshot = {
                "decision": {
                    "trace_id": trace_id,
                    "action": pol_res.action,
                    "risk_score": round(risk_score, 6),
                    "calibrated_pd": round(calibrated_pd, 6),
                    "q_score": round(pol_res.q_score, 6),
                    "tau": round(pol_res.tau, 8),
                    "transaction_amt": round(float(req.transaction_amt), 2),
                    "policy_version": current_bundle.policy_version,
                    "bundle_version": current_bundle.bundle_version,
                    "feature_asof": int(req.transaction_dt),
                },
                "rules": {
                    "hard_hits_count": len(pol_res.hard_hits),
                    "soft_hits_count": len(pol_res.soft_hits),
                    "rules_hit": list(pol_res.rules_hit),
                    "triggered_details": pol_res.triggered_details,
                    "policy_version": current_bundle.policy_version,
                },
                "features": sanitized_feats,
                "contributions": shap_res,
            }
            evidence_digest = sha256_json(base_snapshot)
            for root_key in ("decision", "rules", "features", "contributions"):
                base_snapshot[root_key]["evidence_digest"] = evidence_digest

            response_payload = {
                "trace_id": trace_id,
                "risk_score": round(risk_score, 6),
                "calibrated_pd": round(calibrated_pd, 6),
                "rules_hit": list(pol_res.rules_hit),
                "shap_top3": shap_res["shap_top3"],
                "action": pol_res.action,
                "policy_version": current_bundle.policy_version,
            }

            pre_audit_latency_ms = round((time.perf_counter() - req_start) * 1000.0, 3)

            return AuditRecord(
                trace_id=trace_id,
                transaction_id=req.transaction_id,
                request_digest=request_digest,
                bundle_version=current_bundle.bundle_version,
                policy_version=current_bundle.policy_version,
                evidence_digest=evidence_digest,
                score=round(risk_score, 6),
                calibrated_pd=round(calibrated_pd, 6),
                rules_hit=list(pol_res.rules_hit),
                shap_top3=shap_res["shap_top3"],
                action=pol_res.action,
                feature_asof=int(req.transaction_dt),
                latency_ms=pre_audit_latency_ms,
                evidence_snapshot=base_snapshot,
                response_payload=response_payload,
                allowed_scopes=["default"],
            )

        try:
            audit, was_replay = repo.score_and_commit(
                transaction_id=req.transaction_id,
                event_ts=req.transaction_dt,
                transaction_amt=req.transaction_amt,
                entity_keys=entity_keys,
                request_digest=request_digest,
                input_digest=current_bundle.manifest.get("input_digest", "online"),
                mode=current_bundle.mode,
                scorer_fn=_score_from_profiles,
            )
            total_ms = (time.perf_counter() - req_start) * 1000.0
            audit.total_latency_ms = round(total_ms, 3)
            repo.log_request(
                request_id=request_id,
                endpoint="/v1/risk/score",
                transaction_id=req.transaction_id,
                trace_id=audit.trace_id,
                request_digest=request_digest,
                http_status=200,
                outcome="idempotent_replay" if was_replay else "scored",
                latency_ms=total_ms,
            )
            return ScoreResponse.model_validate(audit.response_payload)
        except IdempotencyConflictError as exc:
            repo.log_request(
                request_id=request_id,
                endpoint="/v1/risk/score",
                transaction_id=req.transaction_id,
                trace_id=None,
                request_digest=request_digest,
                http_status=409,
                outcome="digest_conflict",
                latency_ms=(time.perf_counter() - req_start) * 1000.0,
            )
            raise HTTPException(
                status_code=409,
                detail={"code": "REQUEST_DIGEST_MISMATCH", "message": str(exc)},
            ) from exc
        except LateEventError as exc:
            repo.log_request(
                request_id=request_id,
                endpoint="/v1/risk/score",
                transaction_id=req.transaction_id,
                trace_id=None,
                request_digest=request_digest,
                http_status=409,
                outcome="late_event_rejected",
                latency_ms=(time.perf_counter() - req_start) * 1000.0,
            )
            raise HTTPException(
                status_code=409,
                detail={"code": "LATE_EVENT_BEFORE_SEALED_WATERMARK", "message": str(exc)},
            ) from exc
        except AuditPersistenceError as exc:
            repo.log_request(
                request_id=request_id,
                endpoint="/v1/risk/score",
                transaction_id=req.transaction_id,
                trace_id=None,
                request_digest=request_digest,
                http_status=503,
                outcome="audit_persistence_failed",
                latency_ms=(time.perf_counter() - req_start) * 1000.0,
            )
            raise HTTPException(
                status_code=503,
                detail={"code": "AUDIT_WRITE_FAILED", "message": "Audit persistence failed; transaction rolled back."},
            ) from exc

    @app.post("/v1/copilot/investigate", response_model=CaseInvestigationCard)
    def investigate_case(
        req: InvestigateRequest,
        authorization: str | None = Header(default=None, alias="Authorization"),
    ) -> CaseInvestigationCard:
        req_start = time.perf_counter()
        request_id = f"req-{uuid.uuid4().hex[:12]}"
        app.state.last_investigate_meta = {
            "invoked_llm": False,
            "request_id_digest": None,
            "response_model": None,
            "latency_ms": 0.0,
        }

        # 1. Authenticate FIRST (never touch evidence tools or LLM before authorization)
        auth = _extract_auth_context(authorization, cfg)
        if auth is None or auth["role"] not in {"analyst", "admin"}:
            lat_ms = round((time.perf_counter() - req_start) * 1000.0, 3)
            app.state.last_investigate_meta["latency_ms"] = lat_ms
            repo.log_request(
                request_id=request_id,
                endpoint="/v1/copilot/investigate",
                transaction_id=None,
                trace_id=req.trace_id,
                request_digest=None,
                http_status=403,
                outcome="unauthorized",
                latency_ms=lat_ms,
            )
            raise HTTPException(
                status_code=403,
                detail={"code": "FORBIDDEN", "message": "Analyst authorization required"},
            )

        # 2. Fetch case metadata from read-only view
        case_record = repo.get_case_evidence(req.trace_id)
        if case_record is None:
            lat_ms = round((time.perf_counter() - req_start) * 1000.0, 3)
            app.state.last_investigate_meta["latency_ms"] = lat_ms
            repo.log_request(
                request_id=request_id,
                endpoint="/v1/copilot/investigate",
                transaction_id=None,
                trace_id=req.trace_id,
                request_digest=None,
                http_status=404,
                outcome="case_not_found",
                latency_ms=lat_ms,
            )
            raise HTTPException(
                status_code=404,
                detail={"code": "CASE_NOT_FOUND", "message": "Case trace_id not found"},
            )

        # 3. Scope check (prevent cross-tenant / cross-queue case leakage)
        case_scopes = set(case_record.get("allowed_scopes") or ["default"])
        if auth["role"] != "admin" and not (auth["scopes"] & case_scopes):
            lat_ms = round((time.perf_counter() - req_start) * 1000.0, 3)
            app.state.last_investigate_meta["latency_ms"] = lat_ms
            repo.log_request(
                request_id=request_id,
                endpoint="/v1/copilot/investigate",
                transaction_id=None,
                trace_id=req.trace_id,
                request_digest=None,
                http_status=403,
                outcome="scope_forbidden",
                latency_ms=lat_ms,
            )
            raise HTTPException(
                status_code=403,
                detail={"code": "FORBIDDEN", "message": "Case outside authorized scope"},
            )

        # 4. Reject APPROVE cases with 409 NOT_REVIEWABLE before any tool or LLM invocation
        if case_record["action"] == "APPROVE":
            lat_ms = round((time.perf_counter() - req_start) * 1000.0, 3)
            app.state.last_investigate_meta["latency_ms"] = lat_ms
            repo.log_request(
                request_id=request_id,
                endpoint="/v1/copilot/investigate",
                transaction_id=None,
                trace_id=req.trace_id,
                request_digest=None,
                http_status=409,
                outcome="not_reviewable",
                latency_ms=lat_ms,
            )
            raise HTTPException(
                status_code=409,
                detail={"code": "NOT_REVIEWABLE", "message": "APPROVE cases are not reviewable"},
            )

        # 5. Execute evidence-verified investigation for REVIEW / REJECT only
        ver, meta = orchestrator.investigate(
            case_record=case_record,
            question=req.question,
            mode=req.mode,
            llm_client=app.state.llm_client,
        )
        lat_ms = round((time.perf_counter() - req_start) * 1000.0, 3)
        app.state.last_investigate_meta = {
            "invoked_llm": bool(meta.get("invoked_llm", False)),
            "request_id_digest": meta.get("request_id_digest"),
            "response_model": meta.get("response_model"),
            "latency_ms": lat_ms,
        }
        repo.log_request(
            request_id=request_id,
            endpoint="/v1/copilot/investigate",
            transaction_id=None,
            trace_id=req.trace_id,
            request_digest=case_record["evidence_digest"],
            http_status=200,
            outcome=f"investigated:{ver.card.status}:{meta.get('failure_reason') or 'ok'}",
            latency_ms=lat_ms,
        )
        return ver.card

    # Optional static portal mount when portal/index.html exists
    resolved_portal = portal_dir or (Path.cwd() / "portal")
    if (resolved_portal / "index.html").exists():
        @app.get("/", include_in_schema=False)
        def serve_portal_index() -> FileResponse:
            return FileResponse(resolved_portal / "index.html")

        app.mount("/portal", StaticFiles(directory=str(resolved_portal), html=True), name="portal")

    return app
