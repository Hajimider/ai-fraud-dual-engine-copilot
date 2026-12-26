"""End-to-end deterministic pipeline orchestration following Section 2 of architecture_spec.md."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from fraud.config import Settings, compute_code_digest, utc_now_iso
from fraud.evaluation.runner import run_ai_evaluation
from fraud.features.replay import FEATURE_COLUMNS, replay_causal_features
from fraud.ingest.loader import generate_demo_dataset, load_full_ieee
from fraud.models.bundle import load_and_verify_bundle, save_model_bundle
from fraud.models.calibration import compute_binary_metrics, sigmoid
from fraud.models.trainer import train_dual_models
from fraud.policy.backtest import run_fixed_capacity_backtest
from fraud.policy.rules import compile_and_gate_policy
from fraud.portal.export import export_portal_snapshot
from fraud.store.repository import run_sql_migrations


def _make_run_id(mode: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{mode}_{stamp}"


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


def resolve_latest_bundle_dir(artifacts_dir: Path, mode: str) -> Path:
    latest_file = artifacts_dir / mode / "latest.json"
    if not latest_file.exists():
        raise FileNotFoundError(
            f"No latest.json found for mode='{mode}' under {artifacts_dir / mode}. Run pipeline first."
        )
    meta = json.loads(latest_file.read_text(encoding="utf-8"))
    rel_bundle = meta["bundle_rel_path"]
    return artifacts_dir / Path(rel_bundle)


def run_full_pipeline(
    *,
    mode: str = "demo",
    raw_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    settings: Settings | None = None,
    seed: int = 2026,
    database_url: str | None = None,
    publish_portal: bool = True,
) -> dict[str, Any]:
    """Execute the complete reproducible fraud pipeline for mode in {'demo', 'full'}."""
    if mode not in ("demo", "full"):
        raise ValueError(f"Mode must be 'demo' or 'full', got {mode!r}")

    cfg = settings or Settings.from_env()
    art_root = Path(artifacts_dir) if artifacts_dir is not None else cfg.artifacts_dir
    run_id = _make_run_id(mode)
    run_dir = art_root / mode / run_id
    bundle_dir = run_dir / "bundle"
    run_dir.mkdir(parents=True, exist_ok=True)

    timings: dict[str, float] = {}
    t_total = time.perf_counter()

    # Optional DB migration when database URL is configured
    db_url = database_url or cfg.database_url
    db_migrations: list[str] = []
    if db_url:
        t0 = time.perf_counter()
        db_migrations = run_sql_migrations(db_url)
        timings["db_migrate_sec"] = round(time.perf_counter() - t0, 3)

    # 1. Ingest & lock temporal split manifest
    t0 = time.perf_counter()
    if mode == "full":
        source_dir = Path(raw_dir) if raw_dir is not None else cfg.raw_data_dir
        ingest = load_full_ieee(source_dir)
    else:
        ingest = generate_demo_dataset(
            n_rows=12_000,
            seed=seed,
            save_separate_dir=run_dir / "synthetic_inputs",
        )
    timings["ingest_sec"] = round(time.perf_counter() - t0, 3)
    _write_json(run_dir / "split_manifest.json", ingest.split_manifest)

    # 2. O(N) causal feature replay (strictly past-only windows + 7d label maturity)
    t0 = time.perf_counter()
    features_df = replay_causal_features(ingest.df, cfg.hash_secret)
    timings["feature_replay_sec"] = round(time.perf_counter() - t0, 3)

    X_all = features_df[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    y_all = ingest.df["isFraud"].to_numpy(dtype=np.int64)

    # 3. Train LightGBM + XGBoost on Block 0-3 and calibrate on Block 4 days 0-9
    t0 = time.perf_counter()
    train_art = train_dual_models(
        X_all,
        y_all,
        ingest.masks,
        seed=seed,
        mode=mode,
    )
    timings["train_and_calibrate_sec"] = round(time.perf_counter() - t0, 3)

    # 4. Compile & Wilson-gate R01-R11 + freeze tau on Block 4 policy subset (days 10-18)
    t0 = time.perf_counter()
    train_full_m = ingest.masks["train_full"]
    policy_m = ingest.masks["policy"]
    policy_config = compile_and_gate_policy(
        features_df.loc[train_full_m],
        features_df.loc[policy_m],
        y_all[policy_m],
        train_art.lgb_calibrated_pd[policy_m],
        mode=mode,
    )
    timings["policy_compile_sec"] = round(time.perf_counter() - t0, 3)

    # 5. Sign & freeze model bundle BEFORE unsealing blind test labels (Block 5-6)
    code_digest = compute_code_digest()
    manifest = save_model_bundle(
        bundle_dir,
        mode=mode,
        run_id=run_id,
        lgb_model=train_art.lgb_model,
        xgb_model=train_art.xgb_model,
        lgb_calibrator=train_art.lgb_calibrator,
        xgb_calibrator=train_art.xgb_calibrator,
        policy_config=policy_config,
        input_digest=ingest.input_digest,
        split_digest=ingest.split_manifest["split_digest"],
        code_digest=code_digest,
        seed=ingest.seed,
    )
    # Verify round-trip digest integrity immediately
    load_and_verify_bundle(bundle_dir)

    # 6. Unseal Block 5-6 blind test ONCE after bundle manifest is signed
    t0 = time.perf_counter()
    blind_m = ingest.masks["blind_test"]
    y_blind = y_all[blind_m]

    lgb_blind_metrics = compute_binary_metrics(
        y_blind,
        np.asarray(sigmoid(train_art.lgb_raw_margins[blind_m]), dtype=np.float64),
        train_art.lgb_calibrated_pd[blind_m],
    )
    xgb_blind_metrics = compute_binary_metrics(
        y_blind,
        np.asarray(sigmoid(train_art.xgb_raw_margins[blind_m]), dtype=np.float64),
        train_art.xgb_calibrated_pd[blind_m],
    )

    model_reports = {
        "lightgbm": {
            "role": "primary",
            "val_pr_auc_block3": train_art.lgb_val_pr_auc,
            "best_params": train_art.lgb_best_params,
            "calibrator": train_art.lgb_calibrator.to_dict(),
            "calibration_slice": train_art.calibration_metrics["lightgbm"],
            "blind_test": lgb_blind_metrics,
            "global_shap_importance": train_art.global_shap_importance,
        },
        "xgboost": {
            "role": "challenger",
            "val_pr_auc_block3": train_art.xgb_val_pr_auc,
            "best_params": train_art.xgb_best_params,
            "calibrator": train_art.xgb_calibrator.to_dict(),
            "calibration_slice": train_art.calibration_metrics["xgboost"],
            "blind_test": xgb_blind_metrics,
        },
    }

    backtest_report = run_fixed_capacity_backtest(
        ingest.df.loc[blind_m],
        features_df.loc[blind_m],
        train_art.lgb_calibrated_pd[blind_m],
        policy_config,
    )
    timings["blind_backtest_sec"] = round(time.perf_counter() - t0, 3)

    # 7. Run 80-case frozen AI Eval (offline deterministic regression)
    t0 = time.perf_counter()
    ai_eval_report = run_ai_evaluation(mode="offline", settings=cfg)
    timings["ai_eval_sec"] = round(time.perf_counter() - t0, 3)

    timings["total_sec"] = round(time.perf_counter() - t_total, 3)

    # Persist run reports & relative-path latest.json
    _write_json(run_dir / "model_reports.json", model_reports)
    _write_json(run_dir / "policy_report.json", policy_config)
    _write_json(run_dir / "backtest_report.json", backtest_report)
    _write_json(run_dir / "ai_eval_report.json", ai_eval_report)

    versions = {
        "bundle_version": manifest["bundle_version"],
        "policy_version": manifest["policy_version"],
        "input_digest": ingest.input_digest,
        "split_digest": ingest.split_manifest["split_digest"],
        "code_digest": code_digest,
        "seed": ingest.seed,
    }

    run_summary = {
        "mode": mode,
        "run_id": run_id,
        "generated_at": utc_now_iso(),
        "source_kind": ingest.source_kind,
        "versions": versions,
        "timings": timings,
        "db_migrations_applied": db_migrations,
        "bundle_rel_path": f"{mode}/{run_id}/bundle",
        "run_rel_path": f"{mode}/{run_id}",
    }
    _write_json(run_dir / "run_summary.json", run_summary)
    _write_json(art_root / mode / "latest.json", run_summary)

    # Export portal snapshot (both per-run and top-level artifacts/portal_snapshot.json)
    snapshot = export_portal_snapshot(
        run_dir / "portal_snapshot.json",
        mode=mode,
        run_id=run_id,
        versions=versions,
        split_manifest=ingest.split_manifest,
        model_reports=model_reports,
        policy_config=policy_config,
        backtest_report=backtest_report,
        ai_eval_report=ai_eval_report,
    )
    if publish_portal:
        export_portal_snapshot(
            art_root / "portal_snapshot.json",
            mode=mode,
            run_id=run_id,
            versions=versions,
            split_manifest=ingest.split_manifest,
            model_reports=model_reports,
            policy_config=policy_config,
            backtest_report=backtest_report,
            ai_eval_report=ai_eval_report,
        )
        _write_json(art_root / "eval_summary.json", ai_eval_report)

    return {
        "run_summary": run_summary,
        "model_reports": model_reports,
        "policy_config": policy_config,
        "backtest_summary": backtest_report["by_engine_budget"],
        "ai_eval_summary": ai_eval_report["offline_metrics"],
        "portal_snapshot": snapshot,
    }
