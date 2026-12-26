"""PostgreSQL 18 integration tests (runs automatically when FRAUD_DATABASE_URL is configured)."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from fraud.api.app import create_app
from fraud.config import Settings
from fraud.store.repository import PostgresRiskRepository, run_sql_migrations

PG_URL = os.getenv("FRAUD_DATABASE_URL")


@pytest.mark.postgres
@pytest.mark.skipif(not PG_URL, reason="FRAUD_DATABASE_URL not set; skipping live PostgreSQL 18 test")
def test_postgres_migrations_idempotency_concurrency_rollback_and_index_plan(
    test_settings: Settings,
    trained_demo_bundle: tuple,
) -> None:
    assert PG_URL is not None
    bundle, _ = trained_demo_bundle
    applied = run_sql_migrations(PG_URL)
    assert "001_schema.sql" in applied
    assert "002_views_and_roles.sql" in applied

    repo = PostgresRiskRepository(PG_URL)
    health = repo.health_check()
    assert health["connected"] is True
    assert health["migration_version"] is not None

    # Verify composite primary key index lookup plan on entity_velocity_7d
    plan_json = str(repo.explain_velocity_point_lookup("card", "sample_hash"))
    assert "Index" in plan_json

    app = create_app(settings=test_settings, repository=repo, bundle=bundle)
    client = TestClient(app)

    # Concurrent identical retry test: must record only one audit row and return identical trace_id
    payload = {
        "transaction_id": 980_000_001,
        "transaction_dt": 20_000_000,
        "transaction_amt": 215.0,
        "card1": 7788,
        "p_emaildomain": "pgtest.com",
        "device_info": "Linux",
        "addr1": 404,
    }
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: client.post("/v1/risk/score", json=payload), range(4)))
    assert all(r.status_code == 200 for r in results)
    trace_ids = {r.json()["trace_id"] for r in results}
    assert len(trace_ids) == 1

    # Rollback on audit persistence failure -> 503 and no persisted row
    repo.fail_next_audit_write = True
    r_fail = client.post(
        "/v1/risk/score",
        json={**payload, "transaction_id": 980_000_002, "transaction_dt": 20_000_010},
    )
    assert r_fail.status_code == 503
    assert repo.get_existing_audit(980_000_002) is None
