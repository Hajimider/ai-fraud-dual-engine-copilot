"""Local concurrency latency benchmark (10 workers x 1,000 scoring requests after warmup)."""

from __future__ import annotations

import os
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from fraud.config import Settings, sha256_json, utc_now_iso
from fraud.features.entities import EntityHasher
from fraud.features.replay import OnlineFeatureComputer
from fraud.models.bundle import ModelBundle
from fraud.models.calibration import sigmoid
from fraud.models.trainer import predict_lgb_raw_margin
from fraud.policy.rules import evaluate_single_policy
from fraud.store.repository import AuditRecord, InMemoryRiskRepository, RiskRepository


def _percentiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"p50_ms": None, "p95_ms": None, "p99_ms": None, "mean_ms": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
    }


def run_latency_benchmark(
    bundle: ModelBundle,
    *,
    repository: RiskRepository | None = None,
    settings: Settings | None = None,
    n_requests: int = 1_000,
    concurrency: int = 10,
    warmup: int = 30,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run warmed-up multi-threaded latency benchmark reporting profile lookup and end-to-end p50/p95/p99."""
    cfg = settings or Settings.from_env()
    repo = repository or InMemoryRiskRepository()
    hasher = EntityHasher(cfg.hash_secret)
    rng = np.random.default_rng(seed)

    base_ts = 16_000_000
    cards = [int(c) for c in rng.integers(1000, 1400, size=n_requests + warmup)]
    emails = [f"bench{int(i)}.com" for i in rng.integers(1, 20, size=n_requests + warmup)]
    devices = [f"dev-{int(i)}" for i in rng.integers(1, 30, size=n_requests + warmup)]
    addrs = [int(a) for a in rng.integers(100, 300, size=n_requests + warmup)]
    amts = [round(float(x), 2) for x in rng.lognormal(4.2, 0.7, size=n_requests + warmup)]

    wave_size = max(1, concurrency * 4)

    def _run_one(idx: int, ev_ts: int) -> tuple[float, float, bool]:
        t0 = time.perf_counter()
        tx_id = 80_000_000 + idx
        amt = amts[idx]
        ekeys = {
            "card": hasher.hash_value("card", cards[idx]),
            "email": hasher.hash_value("email", emails[idx]),
            "device": hasher.hash_value("device", devices[idx]),
            "addr": hasher.hash_value("addr", addrs[idx]),
        }
        req_digest = sha256_json({"tx_id": tx_id, "ev_ts": ev_ts, "amt": amt})
        lookup_elapsed_ms = 0.0

        def _scorer(profiles) -> AuditRecord:
            nonlocal lookup_elapsed_ms
            lookup_elapsed_ms = (time.perf_counter() - t0) * 1000.0
            vec, feat_dict = OnlineFeatureComputer.build_feature_vector(ev_ts, amt, profiles)
            margin = float(predict_lgb_raw_margin(bundle.lgb_model, vec.reshape(1, -1))[0])
            raw_p = float(sigmoid(margin))
            cal_p = float(bundle.lgb_calibrator.predict_proba(margin))
            pol = evaluate_single_policy(feat_dict, cal_p, bundle.policy_config)
            shap_res = bundle.shap_explainer.explain_single(vec, top_k=3)
            trace_id = f"trc-bench-{tx_id}"
            return AuditRecord(
                trace_id=trace_id,
                transaction_id=tx_id,
                request_digest=req_digest,
                bundle_version=bundle.bundle_version,
                policy_version=bundle.policy_version,
                evidence_digest="bench",
                score=raw_p,
                calibrated_pd=cal_p,
                rules_hit=pol.rules_hit,
                shap_top3=shap_res["shap_top3"],
                action=pol.action,
                feature_asof=ev_ts,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                evidence_snapshot={},
                response_payload={},
            )

        try:
            repo.score_and_commit(
                transaction_id=tx_id,
                event_ts=ev_ts,
                transaction_amt=amt,
                entity_keys=ekeys,
                request_digest=req_digest,
                input_digest="benchmark",
                mode=bundle.mode,
                scorer_fn=_scorer,
            )
            total_ms = (time.perf_counter() - t0) * 1000.0
            return lookup_elapsed_ms, total_ms, True
        except Exception:
            total_ms = (time.perf_counter() - t0) * 1000.0
            return lookup_elapsed_ms, total_ms, False

    # Warmup sequentially
    for i in range(warmup):
        _run_one(i, base_ts)

    # Measured concurrent run (batch by identical timestamp wave to guarantee causal order)
    lookup_latencies: list[float] = []
    score_latencies: list[float] = []
    errors = 0

    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        wave_num = 1
        for wave_start in range(warmup, warmup + n_requests, wave_size):
            wave_end = min(warmup + n_requests, wave_start + wave_size)
            wave_ts = base_ts + wave_num
            wave_num += 1
            futs = [pool.submit(_run_one, idx, wave_ts) for idx in range(wave_start, wave_end)]
            for fut in futs:
                lu_ms, sc_ms, ok = fut.result()
                lookup_latencies.append(lu_ms)
                score_latencies.append(sc_ms)
                if not ok:
                    errors += 1
    wall_elapsed = max(1e-6, time.perf_counter() - wall_start)

    return {
        "generated_at": utc_now_iso(),
        "mode": bundle.mode,
        "backend": repo.health_check().get("backend", "unknown"),
        "requests": n_requests,
        "concurrency": concurrency,
        "warmup": warmup,
        "errors": errors,
        "error_rate": round(errors / n_requests, 6) if n_requests > 0 else 0.0,
        "throughput_rps": round(n_requests / wall_elapsed, 2),
        "wall_seconds": round(wall_elapsed, 3),
        "profile_lookup_latency": _percentiles(lookup_latencies),
        "scoring_latency": _percentiles(score_latencies),
        "targets_met": {
            "profile_lookup_p95_le_10ms": bool(
                (_percentiles(lookup_latencies)["p95_ms"] or 999.0) <= 10.0
            ),
            "scoring_p95_le_100ms": bool(
                (_percentiles(score_latencies)["p95_ms"] or 999.0) <= 100.0
            ),
        },
        "hardware": {
            "cpu_count": os.cpu_count(),
            "platform": platform.system(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
        },
    }
