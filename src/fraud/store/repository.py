"""Transactional risk state repository for PostgreSQL 18 and in-memory execution.

Implements:
- Composite-key point lookup on (entity_type, entity_key)
- Same-second pending staging & atomic watermark advance
- Ordered entity locking to prevent deadlocks and duplicate increments
- Idempotent retries (same digest -> original trace_id; different digest -> 409)
- Late-event rejection (< sealed_ts -> 409)
- Transactional rollback on audit persistence failure (returns 503, never default APPROVE)
"""

from __future__ import annotations

import json
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psycopg2
from psycopg2.extras import Json, RealDictCursor, execute_values

from fraud.features.entities import ENTITY_TYPES
from fraud.features.replay import (
    WINDOW_1D_SECONDS,
    WINDOW_7D_SECONDS,
    WINDOW_30D_SECONDS,
    EntityProfileState,
)


class IdempotencyConflictError(RuntimeError):
    """Raised when the same transaction_id is submitted with a different request_digest (HTTP 409)."""


class LateEventError(RuntimeError):
    """Raised when an incoming event_ts precedes the sealed watermark (HTTP 409)."""


class AuditPersistenceError(RuntimeError):
    """Raised when transactional persistence of audit/state fails (HTTP 503)."""


@dataclass
class AuditRecord:
    trace_id: str
    transaction_id: int
    request_digest: str
    bundle_version: str
    policy_version: str
    evidence_digest: str
    score: float
    calibrated_pd: float
    rules_hit: list[str]
    shap_top3: list[dict[str, Any]]
    action: str
    feature_asof: int
    latency_ms: float
    evidence_snapshot: dict[str, Any]
    response_payload: dict[str, Any]
    allowed_scopes: list[str] = field(default_factory=lambda: ["default"])
    total_latency_ms: float | None = None


def run_sql_migrations(database_url: str, sql_dir: Path | None = None) -> list[str]:
    """Execute idempotent SQL migration scripts in sql/ against PostgreSQL 18."""
    migrations_dir = sql_dir or (Path(__file__).resolve().parents[3] / "sql")
    sql_files = sorted(p for p in migrations_dir.glob("*.sql") if p.name[:3].isdigit())
    applied: list[str] = []

    conn = psycopg2.connect(database_url)
    try:
        conn.autocommit = False
        with conn.cursor() as cur:
            for path in sql_files:
                # 003_reconciliation_queries.sql contains SELECT verification queries, not DDL migrations
                if "reconciliation" in path.name:
                    continue
                version = path.name
                sql_text = path.read_text(encoding="utf-8")
                cur.execute(sql_text)
                cur.execute(
                    """
                    INSERT INTO risk.schema_migrations (version)
                    VALUES (%s)
                    ON CONFLICT (version) DO NOTHING
                    """,
                    (version,),
                )
                applied.append(version)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    return applied


class RiskRepository(ABC):
    """Abstract storage interface for online scoring, label replay, and read-only copilot evidence."""

    @abstractmethod
    def health_check(self) -> dict[str, Any]:
        """Return DB/migration/watermark health metadata."""

    @abstractmethod
    def get_existing_audit(self, transaction_id: int) -> AuditRecord | None:
        """Look up existing decision audit by transaction_id."""

    @abstractmethod
    def get_case_evidence(self, trace_id: str) -> dict[str, Any] | None:
        """Read-only whitelisted evidence view lookup by trace_id."""

    @abstractmethod
    def score_and_commit(
        self,
        *,
        transaction_id: int,
        event_ts: int,
        transaction_amt: float,
        entity_keys: dict[str, str | None],
        request_digest: str,
        input_digest: str,
        mode: str,
        scorer_fn: Callable[[dict[str, EntityProfileState]], AuditRecord],
    ) -> tuple[AuditRecord, bool]:
        """Atomically verify idempotency/watermark, fetch past-only profiles, run scorer_fn, and commit.

        Returns (audit_record, was_idempotent_replay).
        """

    @abstractmethod
    def deliver_label_event(
        self,
        transaction_id: int,
        is_fraud: int,
        available_at: int,
    ) -> None:
        """Record a matured/pending label event (replayer role only)."""

    @abstractmethod
    def log_request(
        self,
        *,
        request_id: str,
        endpoint: str,
        transaction_id: int | None,
        trace_id: str | None,
        request_digest: str | None,
        http_status: int,
        outcome: str,
        latency_ms: float,
    ) -> None:
        """Append request/retry/failure audit entry to risk.request_log."""

    @abstractmethod
    def seed_case_audit(self, record: AuditRecord) -> None:
        """Insert a frozen audit record directly (used for isolated evaluation/test fixtures)."""


class InMemoryRiskRepository(RiskRepository):
    """Thread-safe in-memory repository with exact PostgreSQL 18 transactional & same-second semantics."""

    def __init__(self, *, fail_next_audit_write: bool = False) -> None:
        self._lock = threading.RLock()
        self.fail_next_audit_write = fail_next_audit_write
        self.sealed_ts: int = -1
        self.pending_ts: int | None = None

        # (entity_type, entity_key) -> list of event dicts {ts, tx_id, amt, is_fraud, available_at}
        self._entity_events: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self._pending_events: list[tuple[str, str, dict[str, Any]]] = []
        self._raw_transactions: dict[int, dict[str, Any]] = {}
        self._label_events: dict[int, dict[str, Any]] = {}
        self._audits_by_tx: dict[int, AuditRecord] = {}
        self._audits_by_trace: dict[str, AuditRecord] = {}
        self.request_logs: list[dict[str, Any]] = []

    def health_check(self) -> dict[str, Any]:
        with self._lock:
            return {
                "backend": "memory",
                "connected": True,
                "migration_version": "002_views_and_roles.sql",
                "sealed_ts": self.sealed_ts,
                "pending_ts": self.pending_ts,
                "audit_count": len(self._audits_by_trace),
            }

    def get_existing_audit(self, transaction_id: int) -> AuditRecord | None:
        with self._lock:
            return self._audits_by_tx.get(transaction_id)

    def get_case_evidence(self, trace_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._audits_by_trace.get(trace_id)
            if rec is None:
                return None
            return {
                "trace_id": rec.trace_id,
                "bundle_version": rec.bundle_version,
                "policy_version": rec.policy_version,
                "evidence_digest": rec.evidence_digest,
                "score": rec.score,
                "calibrated_pd": rec.calibrated_pd,
                "rules_hit": list(rec.rules_hit),
                "shap_top3": list(rec.shap_top3),
                "action": rec.action,
                "feature_asof": rec.feature_asof,
                "evidence_snapshot": json.loads(json.dumps(rec.evidence_snapshot)),
                "allowed_scopes": list(rec.allowed_scopes),
            }

    def _compute_profiles_unlocked(
        self,
        event_ts: int,
        entity_keys: dict[str, str | None],
        extra_events: list[tuple[str, str, dict[str, Any]]] | None = None,
    ) -> dict[str, EntityProfileState]:
        cutoff_1d = event_ts - WINDOW_1D_SECONDS
        cutoff_7d = event_ts - WINDOW_7D_SECONDS
        cutoff_30d = event_ts - WINDOW_30D_SECONDS

        extra_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
        if extra_events:
            for et, key, ev in extra_events:
                extra_by_pair.setdefault((et, key), []).append(ev)

        profiles: dict[str, EntityProfileState] = {}
        for et in ENTITY_TYPES:
            key = entity_keys.get(et)
            if not key:
                profiles[et] = EntityProfileState(missing=True)
                continue
            base_events = self._entity_events.get((et, key), [])
            extra = extra_by_pair.get((et, key))
            events = base_events + extra if extra else base_events
            n1 = 0
            sum1 = 0.0
            n7 = 0
            sum7 = 0.0
            sumsq7 = 0.0
            mature_n = 0
            mature_bad = 0
            events_7d: list[tuple[int, float]] = []

            for ev in events:
                ts = ev["ts"]
                if ts >= event_ts:
                    continue
                amt = ev["amt"]
                if ts >= cutoff_1d:
                    n1 += 1
                    sum1 += amt
                if ts >= cutoff_7d:
                    n7 += 1
                    sum7 += amt
                    sumsq7 += amt * amt
                    events_7d.append((ts, amt))
                if ts >= cutoff_30d:
                    avail = ev.get("available_at")
                    y = ev.get("is_fraud")
                    if avail is not None and y is not None and avail < event_ts:
                        mature_n += 1
                        mature_bad += int(y)

            profiles[et] = EntityProfileState(
                missing=False,
                n1=n1,
                sum1=sum1,
                n7=n7,
                sum7=sum7,
                sumsq7=sumsq7,
                mature_n=mature_n,
                mature_bad=mature_bad,
                events_7d=events_7d,
            )
        return profiles

    def score_and_commit(
        self,
        *,
        transaction_id: int,
        event_ts: int,
        transaction_amt: float,
        entity_keys: dict[str, str | None],
        request_digest: str,
        input_digest: str,
        mode: str,
        scorer_fn: Callable[[dict[str, EntityProfileState]], AuditRecord],
    ) -> tuple[AuditRecord, bool]:
        # Phase 1: short critical section for idempotency check, watermark check, and past-only snapshot
        with self._lock:
            existing = self._audits_by_tx.get(transaction_id)
            if existing is not None:
                if existing.request_digest == request_digest:
                    return existing, True
                raise IdempotencyConflictError(
                    f"Transaction {transaction_id} already exists with different request digest"
                )

            if event_ts < self.sealed_ts:
                raise LateEventError(
                    f"Event timestamp {event_ts} precedes sealed watermark {self.sealed_ts}"
                )
            if self.pending_ts is not None and event_ts < self.pending_ts:
                raise LateEventError(
                    f"Event timestamp {event_ts} precedes active watermark {self.pending_ts}"
                )

            # Compute read-only snapshot at event_ts (including any pending events strictly < event_ts)
            extra_flushed = (
                [item for item in self._pending_events if item[2]["ts"] < event_ts]
                if (self.pending_ts is not None and event_ts > self.pending_ts)
                else []
            )
            profiles = self._compute_profiles_unlocked(
                event_ts, entity_keys, extra_events=extra_flushed
            )

        # Phase 2: run CPU-bound model + SHAP inference outside repository lock for full concurrency
        audit = scorer_fn(profiles)

        # Phase 3: atomic commit under lock with full rollback protection
        with self._lock:
            existing = self._audits_by_tx.get(transaction_id)
            if existing is not None:
                if existing.request_digest == request_digest:
                    return existing, True
                raise IdempotencyConflictError(
                    f"Transaction {transaction_id} already exists with different request digest"
                )
            if event_ts < self.sealed_ts or (
                self.pending_ts is not None and event_ts < self.pending_ts
            ):
                raise LateEventError(
                    f"Event timestamp {event_ts} precedes active watermark"
                )

            prev_sealed = self.sealed_ts
            prev_pending = self.pending_ts
            flushed_items: list[tuple[str, str, dict[str, Any]]] = []
            try:
                if self.pending_ts is not None and event_ts > self.pending_ts:
                    flushed_items = list(self._pending_events)
                    for et, key, ev in flushed_items:
                        self._entity_events.setdefault((et, key), []).append(ev)
                    self._pending_events.clear()
                    self.sealed_ts = self.pending_ts
                    self.pending_ts = event_ts
                elif self.pending_ts is None:
                    self.pending_ts = event_ts

                if self.fail_next_audit_write:
                    self.fail_next_audit_write = False
                    raise AuditPersistenceError("Injected audit persistence failure")

                self._raw_transactions[transaction_id] = {
                    "transaction_id": transaction_id,
                    "event_ts": event_ts,
                    "transaction_amt": transaction_amt,
                    "entity_keys": dict(entity_keys),
                    "input_digest": input_digest,
                    "mode": mode,
                }
                for et in sorted(ENTITY_TYPES):
                    key = entity_keys.get(et)
                    if key:
                        ev = {
                            "ts": event_ts,
                            "tx_id": transaction_id,
                            "amt": float(transaction_amt),
                            "is_fraud": None,
                            "available_at": None,
                        }
                        self._pending_events.append((et, key, ev))

                self._audits_by_tx[transaction_id] = audit
                self._audits_by_trace[audit.trace_id] = audit
                return audit, False
            except Exception as exc:
                if flushed_items:
                    for et, key, ev in flushed_items:
                        lst = self._entity_events.get((et, key))
                        if lst and lst[-1] is ev:
                            lst.pop()
                    self._pending_events = flushed_items
                self.sealed_ts = prev_sealed
                self.pending_ts = prev_pending
                if isinstance(exc, (AuditPersistenceError, IdempotencyConflictError, LateEventError)):
                    raise
                raise AuditPersistenceError(f"Audit transaction failed: {exc}") from exc

    def deliver_label_event(
        self,
        transaction_id: int,
        is_fraud: int,
        available_at: int,
    ) -> None:
        with self._lock:
            self._label_events[transaction_id] = {
                "transaction_id": transaction_id,
                "is_fraud": int(is_fraud),
                "available_at": int(available_at),
            }
            for events in self._entity_events.values():
                for ev in events:
                    if ev["tx_id"] == transaction_id:
                        ev["is_fraud"] = int(is_fraud)
                        ev["available_at"] = int(available_at)
            for _, _, ev in self._pending_events:
                if ev["tx_id"] == transaction_id:
                    ev["is_fraud"] = int(is_fraud)
                    ev["available_at"] = int(available_at)

    def log_request(
        self,
        *,
        request_id: str,
        endpoint: str,
        transaction_id: int | None,
        trace_id: str | None,
        request_digest: str | None,
        http_status: int,
        outcome: str,
        latency_ms: float,
    ) -> None:
        with self._lock:
            self.request_logs.append(
                {
                    "request_id": request_id,
                    "endpoint": endpoint,
                    "transaction_id": transaction_id,
                    "trace_id": trace_id,
                    "request_digest": request_digest,
                    "http_status": http_status,
                    "outcome": outcome,
                    "latency_ms": round(float(latency_ms), 3),
                }
            )

    def seed_case_audit(self, record: AuditRecord) -> None:
        with self._lock:
            self._audits_by_tx[record.transaction_id] = record
            self._audits_by_trace[record.trace_id] = record


class PostgresRiskRepository(RiskRepository):
    """PostgreSQL 18 backed transactional repository with composite-key point lookups and ordered locks."""

    def __init__(self, database_url: str, *, fail_next_audit_write: bool = False) -> None:
        self.database_url = database_url
        self.fail_next_audit_write = fail_next_audit_write

    def _connect(self):
        return psycopg2.connect(self.database_url)

    def health_check(self) -> dict[str, Any]:
        conn = self._connect()
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    "SELECT version FROM risk.schema_migrations ORDER BY version DESC LIMIT 1"
                )
                mig = cur.fetchone()
                cur.execute(
                    "SELECT sealed_ts, pending_ts FROM risk.watermark_state WHERE scope = 'global'"
                )
                wm = cur.fetchone()
                cur.execute("SELECT COUNT(*) AS cnt FROM risk.decision_audit_log")
                cnt = cur.fetchone()
            return {
                "backend": "postgres",
                "connected": True,
                "migration_version": mig["version"] if mig else None,
                "sealed_ts": int(wm["sealed_ts"]) if wm else -1,
                "pending_ts": int(wm["pending_ts"]) if (wm and wm["pending_ts"] is not None) else None,
                "audit_count": int(cnt["cnt"]) if cnt else 0,
            }
        finally:
            conn.close()

    def _row_to_audit(self, row: dict[str, Any]) -> AuditRecord:
        return AuditRecord(
            trace_id=row["trace_id"],
            transaction_id=int(row["transaction_id"]),
            request_digest=row["request_digest"],
            bundle_version=row["bundle_version"],
            policy_version=row["policy_version"],
            evidence_digest=row["evidence_digest"],
            score=float(row["score"]),
            calibrated_pd=float(row["calibrated_pd"]),
            rules_hit=list(row["rules_hit"]),
            shap_top3=list(row["shap_top3"]),
            action=row["action"],
            feature_asof=int(row["feature_asof"]),
            latency_ms=float(row["latency_ms"]),
            total_latency_ms=(
                float(row["total_latency_ms"]) if row.get("total_latency_ms") is not None else None
            ),
            evidence_snapshot=dict(row["evidence_snapshot"]),
            response_payload=dict(row["response_payload"]),
            allowed_scopes=list(row.get("allowed_scopes") or ["default"]),
        )

    def get_existing_audit(self, transaction_id: int) -> AuditRecord | None:
        conn = self._connect()
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    "SELECT * FROM risk.decision_audit_log WHERE transaction_id = %s",
                    (transaction_id,),
                )
                row = cur.fetchone()
                return self._row_to_audit(row) if row else None
        finally:
            conn.close()

    def get_case_evidence(self, trace_id: str) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT trace_id, bundle_version, policy_version, evidence_digest,
                           score, calibrated_pd, rules_hit, shap_top3, action,
                           feature_asof, evidence_snapshot, allowed_scopes
                    FROM risk.v_copilot_case_evidence
                    WHERE trace_id = %s
                    """,
                    (trace_id,),
                )
                row = cur.fetchone()
                if not row:
                    return None
                return {
                    "trace_id": row["trace_id"],
                    "bundle_version": row["bundle_version"],
                    "policy_version": row["policy_version"],
                    "evidence_digest": row["evidence_digest"],
                    "score": float(row["score"]),
                    "calibrated_pd": float(row["calibrated_pd"]),
                    "rules_hit": list(row["rules_hit"]),
                    "shap_top3": list(row["shap_top3"]),
                    "action": row["action"],
                    "feature_asof": int(row["feature_asof"]),
                    "evidence_snapshot": dict(row["evidence_snapshot"]),
                    "allowed_scopes": list(row["allowed_scopes"] or ["default"]),
                }
        finally:
            conn.close()

    def score_and_commit(
        self,
        *,
        transaction_id: int,
        event_ts: int,
        transaction_amt: float,
        entity_keys: dict[str, str | None],
        request_digest: str,
        input_digest: str,
        mode: str,
        scorer_fn: Callable[[dict[str, EntityProfileState]], AuditRecord],
    ) -> tuple[AuditRecord, bool]:
        conn = self._connect()
        try:
            conn.autocommit = False
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                # 1. Idempotency check
                cur.execute(
                    "SELECT * FROM risk.decision_audit_log WHERE transaction_id = %s",
                    (transaction_id,),
                )
                existing = cur.fetchone()
                if existing is not None:
                    conn.rollback()
                    if existing["request_digest"] == request_digest:
                        return self._row_to_audit(existing), True
                    raise IdempotencyConflictError(
                        f"Transaction {transaction_id} already exists with different request digest"
                    )

                # 2. Lock global watermark row & validate monotonicity
                cur.execute(
                    "SELECT sealed_ts, pending_ts FROM risk.watermark_state WHERE scope = 'global' FOR UPDATE"
                )
                wm = cur.fetchone()
                sealed_ts = int(wm["sealed_ts"]) if wm else -1
                pending_ts = int(wm["pending_ts"]) if (wm and wm["pending_ts"] is not None) else None

                if event_ts < sealed_ts or (pending_ts is not None and event_ts < pending_ts):
                    conn.rollback()
                    raise LateEventError(
                        f"Event timestamp {event_ts} precedes watermark (sealed={sealed_ts}, pending={pending_ts})"
                    )

                # Advance global watermark if moving to a strictly newer second
                if pending_ts is not None and event_ts > pending_ts:
                    cur.execute(
                        """
                        UPDATE risk.watermark_state
                        SET sealed_ts = %s, pending_ts = %s, updated_at = NOW()
                        WHERE scope = 'global'
                        """,
                        (pending_ts, event_ts),
                    )
                elif pending_ts is None:
                    cur.execute(
                        """
                        UPDATE risk.watermark_state
                        SET pending_ts = %s, updated_at = NOW()
                        WHERE scope = 'global'
                        """,
                        (event_ts,),
                    )

                # 3. Ordered entity keys for deadlock-free composite-key lookup & locking
                ordered_pairs = sorted(
                    (et, entity_keys[et])
                    for et in ENTITY_TYPES
                    if entity_keys.get(et)
                )

                if ordered_pairs:
                    # Ensure rows exist in entity_velocity_7d, then lock in canonical order
                    execute_values(
                        cur,
                        """
                        INSERT INTO risk.entity_velocity_7d (entity_type, entity_key)
                        VALUES %s
                        ON CONFLICT (entity_type, entity_key) DO NOTHING
                        """,
                        ordered_pairs,
                    )
                    cur.execute(
                        """
                        SELECT entity_type, entity_key, sealed_ts, n1, sum1, sumsq1,
                               n7, sum7, sumsq7, mature_n, mature_bad,
                               pending_ts, pending_count, pending_sum, pending_sumsq, version
                        FROM risk.entity_velocity_7d
                        WHERE (entity_type, entity_key) IN %s
                        ORDER BY entity_type, entity_key
                        FOR UPDATE
                        """,
                        (tuple(ordered_pairs),),
                    )
                    _ = cur.fetchall()

                # 4. Point-in-time exact window + 30d matured label stats via composite-key index on entity_events
                cutoff_1d = event_ts - WINDOW_1D_SECONDS
                cutoff_7d = event_ts - WINDOW_7D_SECONDS
                cutoff_30d = event_ts - WINDOW_30D_SECONDS

                profiles: dict[str, EntityProfileState] = {}
                for et in ENTITY_TYPES:
                    key = entity_keys.get(et)
                    if not key:
                        profiles[et] = EntityProfileState(missing=True)
                        continue
                    cur.execute(
                        """
                        SELECT
                            COUNT(*) FILTER (WHERE event_ts >= %s AND event_ts < %s) AS n1,
                            COALESCE(SUM(transaction_amt) FILTER (WHERE event_ts >= %s AND event_ts < %s), 0.0) AS sum1,
                            COALESCE(SUM(transaction_amt * transaction_amt) FILTER (WHERE event_ts >= %s AND event_ts < %s), 0.0) AS sumsq1,
                            COUNT(*) FILTER (WHERE event_ts >= %s AND event_ts < %s) AS n7,
                            COALESCE(SUM(transaction_amt) FILTER (WHERE event_ts >= %s AND event_ts < %s), 0.0) AS sum7,
                            COALESCE(SUM(transaction_amt * transaction_amt) FILTER (WHERE event_ts >= %s AND event_ts < %s), 0.0) AS sumsq7,
                            COUNT(*) FILTER (
                                WHERE event_ts >= %s AND event_ts < %s
                                  AND available_at IS NOT NULL AND available_at < %s
                                  AND is_fraud IS NOT NULL
                            ) AS mature_n,
                            COALESCE(SUM(is_fraud) FILTER (
                                WHERE event_ts >= %s AND event_ts < %s
                                  AND available_at IS NOT NULL AND available_at < %s
                                  AND is_fraud IS NOT NULL
                            ), 0) AS mature_bad
                        FROM risk.entity_events
                        WHERE entity_type = %s
                          AND entity_key = %s
                          AND event_ts >= %s
                          AND event_ts < %s
                        """,
                        (
                            cutoff_1d, event_ts,
                            cutoff_1d, event_ts,
                            cutoff_1d, event_ts,
                            cutoff_7d, event_ts,
                            cutoff_7d, event_ts,
                            cutoff_7d, event_ts,
                            cutoff_30d, event_ts, event_ts,
                            cutoff_30d, event_ts, event_ts,
                            et, key, cutoff_30d, event_ts,
                        ),
                    )
                    agg = cur.fetchone()
                    profiles[et] = EntityProfileState(
                        missing=False,
                        n1=int(agg["n1"]),
                        sum1=float(agg["sum1"]),
                        n7=int(agg["n7"]),
                        sum7=float(agg["sum7"]),
                        sumsq7=float(agg["sumsq7"]),
                        mature_n=int(agg["mature_n"]),
                        mature_bad=int(agg["mature_bad"]),
                    )

                # 5. Compute model + rules + SHAP score
                audit = scorer_fn(profiles)

                if self.fail_next_audit_write:
                    self.fail_next_audit_write = False
                    raise AuditPersistenceError("Injected audit persistence failure")

                # 6. Persist raw_transactions, entity_events, materialized velocity, and audit log atomically
                cur.execute(
                    """
                    INSERT INTO risk.raw_transactions
                        (transaction_id, event_ts, transaction_amt, card_key, email_key, device_key, addr_key, input_digest, mode)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        transaction_id,
                        event_ts,
                        transaction_amt,
                        entity_keys.get("card"),
                        entity_keys.get("email"),
                        entity_keys.get("device"),
                        entity_keys.get("addr"),
                        input_digest,
                        mode,
                    ),
                )

                if ordered_pairs:
                    event_rows = [
                        (et, key, event_ts, transaction_id, float(transaction_amt))
                        for et, key in ordered_pairs
                    ]
                    execute_values(
                        cur,
                        """
                        INSERT INTO risk.entity_events
                            (entity_type, entity_key, event_ts, transaction_id, transaction_amt)
                        VALUES %s
                        ON CONFLICT (entity_type, entity_key, event_ts, transaction_id) DO NOTHING
                        """,
                        event_rows,
                    )
                    for et, key in ordered_pairs:
                        prof = profiles[et]
                        cur.execute(
                            """
                            UPDATE risk.entity_velocity_7d
                            SET sealed_ts = GREATEST(sealed_ts, %s),
                                n1 = %s,
                                sum1 = %s,
                                n7 = %s,
                                sum7 = %s,
                                sumsq7 = %s,
                                mature_n = %s,
                                mature_bad = %s,
                                pending_ts = %s,
                                pending_count = CASE WHEN pending_ts = %s THEN pending_count + 1 ELSE 1 END,
                                pending_sum = CASE WHEN pending_ts = %s THEN pending_sum + %s ELSE %s END,
                                pending_sumsq = CASE WHEN pending_ts = %s THEN pending_sumsq + %s ELSE %s END,
                                version = version + 1,
                                updated_at = NOW()
                            WHERE entity_type = %s AND entity_key = %s
                            """,
                            (
                                event_ts - 1 if event_ts > 0 else 0,
                                prof.n1,
                                prof.sum1,
                                prof.n7,
                                prof.sum7,
                                prof.sumsq7,
                                prof.mature_n,
                                prof.mature_bad,
                                event_ts,
                                event_ts,
                                event_ts,
                                float(transaction_amt),
                                float(transaction_amt),
                                event_ts,
                                float(transaction_amt * transaction_amt),
                                float(transaction_amt * transaction_amt),
                                et,
                                key,
                            ),
                        )

                cur.execute(
                    """
                    INSERT INTO risk.decision_audit_log (
                        trace_id, transaction_id, request_digest, bundle_version, policy_version,
                        evidence_digest, score, calibrated_pd, rules_hit, shap_top3, action,
                        feature_asof, latency_ms, total_latency_ms, evidence_snapshot, response_payload,
                        allowed_scopes
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                    )
                    """,
                    (
                        audit.trace_id,
                        audit.transaction_id,
                        audit.request_digest,
                        audit.bundle_version,
                        audit.policy_version,
                        audit.evidence_digest,
                        audit.score,
                        audit.calibrated_pd,
                        Json(audit.rules_hit),
                        Json(audit.shap_top3),
                        audit.action,
                        audit.feature_asof,
                        audit.latency_ms,
                        audit.total_latency_ms,
                        Json(audit.evidence_snapshot),
                        Json(audit.response_payload),
                        audit.allowed_scopes,
                    ),
                )

            conn.commit()
            return audit, False
        except psycopg2.IntegrityError as exc:
            conn.rollback()
            # Concurrent idempotent insert race: check existing row
            existing_rec = self.get_existing_audit(transaction_id)
            if existing_rec is not None:
                if existing_rec.request_digest == request_digest:
                    return existing_rec, True
                raise IdempotencyConflictError(
                    f"Concurrent digest conflict for transaction_id={transaction_id}"
                ) from exc
            raise AuditPersistenceError(f"Database integrity error: {exc}") from exc
        except (IdempotencyConflictError, LateEventError, AuditPersistenceError):
            conn.rollback()
            raise
        except Exception as exc:
            conn.rollback()
            raise AuditPersistenceError(f"PostgreSQL transaction failed: {exc}") from exc
        finally:
            conn.close()

    def deliver_label_event(
        self,
        transaction_id: int,
        is_fraud: int,
        available_at: int,
    ) -> None:
        conn = self._connect()
        try:
            conn.autocommit = False
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO risk.label_events (transaction_id, is_fraud, available_at)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (transaction_id) DO UPDATE
                    SET is_fraud = EXCLUDED.is_fraud,
                        available_at = EXCLUDED.available_at
                    """,
                    (transaction_id, int(is_fraud), int(available_at)),
                )
                cur.execute(
                    """
                    UPDATE risk.entity_events
                    SET is_fraud = %s, available_at = %s
                    WHERE transaction_id = %s
                    """,
                    (int(is_fraud), int(available_at), transaction_id),
                )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def log_request(
        self,
        *,
        request_id: str,
        endpoint: str,
        transaction_id: int | None,
        trace_id: str | None,
        request_digest: str | None,
        http_status: int,
        outcome: str,
        latency_ms: float,
    ) -> None:
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO risk.request_log
                        (request_id, endpoint, transaction_id, trace_id, request_digest, http_status, outcome, latency_ms)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        request_id,
                        endpoint,
                        transaction_id,
                        trace_id,
                        request_digest,
                        int(http_status),
                        outcome,
                        round(float(latency_ms), 3),
                    ),
                )
            conn.commit()
        finally:
            conn.close()

    def seed_case_audit(self, record: AuditRecord) -> None:
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO risk.decision_audit_log (
                        trace_id, transaction_id, request_digest, bundle_version, policy_version,
                        evidence_digest, score, calibrated_pd, rules_hit, shap_top3, action,
                        feature_asof, latency_ms, total_latency_ms, evidence_snapshot, response_payload,
                        allowed_scopes
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                    )
                    ON CONFLICT (trace_id) DO NOTHING
                    """,
                    (
                        record.trace_id,
                        record.transaction_id,
                        record.request_digest,
                        record.bundle_version,
                        record.policy_version,
                        record.evidence_digest,
                        record.score,
                        record.calibrated_pd,
                        Json(record.rules_hit),
                        Json(record.shap_top3),
                        record.action,
                        record.feature_asof,
                        record.latency_ms,
                        record.total_latency_ms,
                        Json(record.evidence_snapshot),
                        Json(record.response_payload),
                        record.allowed_scopes,
                    ),
                )
            conn.commit()
        finally:
            conn.close()

    def explain_velocity_point_lookup(self, entity_type: str, entity_key: str) -> dict[str, Any]:
        """Return PostgreSQL EXPLAIN (FORMAT JSON) plan for composite primary key lookup verification."""
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute("SET LOCAL enable_seqscan = off")
                cur.execute(
                    """
                    EXPLAIN (FORMAT JSON)
                    SELECT entity_type, entity_key, sealed_ts, n1, sum1, n7, sum7, sumsq7, mature_n, mature_bad
                    FROM risk.entity_velocity_7d
                    WHERE entity_type = %s AND entity_key = %s
                    """,
                    (entity_type, entity_key),
                )
                plan = cur.fetchone()[0]
            return {"plan": plan}
        finally:
            conn.close()
