"""CLI entrypoint (`fraud-copilot`) for migrations, end-to-end pipeline, API serving, AI eval, portal export, and benchmarking."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import uvicorn

from fraud.api.app import create_app
from fraud.config import Settings
from fraud.evaluation.runner import run_ai_evaluation
from fraud.models.bundle import load_and_verify_bundle
from fraud.pipeline import resolve_latest_bundle_dir, run_full_pipeline
from fraud.portal.benchmark import run_latency_benchmark
from fraud.portal.export import export_portal_snapshot
from fraud.store.repository import (
    InMemoryRiskRepository,
    PostgresRiskRepository,
    run_sql_migrations,
)


def _cmd_migrate(args: argparse.Namespace) -> int:
    cfg = Settings.from_env()
    db_url = args.db_url or cfg.database_url
    if not db_url:
        print("Error: --db-url or FRAUD_DATABASE_URL is required for migrate", file=sys.stderr)
        return 2
    applied = run_sql_migrations(db_url)
    print(json.dumps({"status": "ok", "applied_migrations": applied}, indent=2, ensure_ascii=False))
    return 0


def _cmd_run_all(args: argparse.Namespace) -> int:
    cfg = Settings.from_env()
    mode = "full" if args.full else "demo"
    res = run_full_pipeline(
        mode=mode,
        raw_dir=Path(args.raw_dir) if args.raw_dir else None,
        artifacts_dir=Path(args.artifacts_dir) if args.artifacts_dir else cfg.artifacts_dir,
        settings=cfg,
        seed=args.seed,
        database_url=args.db_url,
        publish_portal=not args.no_publish_portal,
    )
    compact = {
        "mode": res["run_summary"]["mode"],
        "run_id": res["run_summary"]["run_id"],
        "timings": res["run_summary"]["timings"],
        "versions": res["run_summary"]["versions"],
        "lightgbm_blind": {
            "pr_auc": res["model_reports"]["lightgbm"]["blind_test"]["pr_auc"],
            "roc_auc": res["model_reports"]["lightgbm"]["blind_test"]["roc_auc"],
            "brier_calibrated": res["model_reports"]["lightgbm"]["blind_test"]["brier_calibrated"],
        },
        "xgboost_blind": {
            "pr_auc": res["model_reports"]["xgboost"]["blind_test"]["pr_auc"],
            "roc_auc": res["model_reports"]["xgboost"]["blind_test"]["roc_auc"],
            "brier_calibrated": res["model_reports"]["xgboost"]["blind_test"]["brier_calibrated"],
        },
        "policy": {
            "policy_version": res["policy_config"]["policy_version"],
            "enabled_hard_rules": res["policy_config"]["enabled_hard_rules"],
            "enabled_soft_rules": res["policy_config"]["enabled_soft_rules"],
            "tau": res["policy_config"]["tau"],
        },
        "ai_eval_offline_primary": res["ai_eval_summary"]["primary_endpoint"],
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    cfg = Settings.from_env()
    art_dir = Path(args.artifacts_dir) if args.artifacts_dir else cfg.artifacts_dir
    mode = args.mode or cfg.default_mode

    bundle = None
    try:
        bundle_dir = resolve_latest_bundle_dir(art_dir, mode)
        bundle = load_and_verify_bundle(bundle_dir)
    except FileNotFoundError:
        bundle = None

    db_url = args.db_url or cfg.database_url
    repo = PostgresRiskRepository(db_url) if db_url else InMemoryRiskRepository()
    app = create_app(settings=cfg, repository=repo, bundle=bundle)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    cfg = Settings.from_env()
    report = run_ai_evaluation(mode=args.mode, settings=cfg)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def _cmd_export_portal(args: argparse.Namespace) -> int:
    cfg = Settings.from_env()
    art_dir = Path(args.artifacts_dir) if args.artifacts_dir else cfg.artifacts_dir
    mode = args.mode or cfg.default_mode

    if args.run_id:
        run_dir = art_dir / mode / args.run_id
        run_summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
    else:
        latest_meta = json.loads((art_dir / mode / "latest.json").read_text(encoding="utf-8"))
        run_dir = art_dir / Path(latest_meta["run_rel_path"])
        run_summary = latest_meta

    split_manifest = json.loads((run_dir / "split_manifest.json").read_text(encoding="utf-8"))
    model_reports = json.loads((run_dir / "model_reports.json").read_text(encoding="utf-8"))
    policy_config = json.loads((run_dir / "policy_report.json").read_text(encoding="utf-8"))
    backtest_report = json.loads((run_dir / "backtest_report.json").read_text(encoding="utf-8"))
    ai_eval_report = json.loads((run_dir / "ai_eval_report.json").read_text(encoding="utf-8"))
    bench_file = run_dir / "benchmark_report.json"
    bench_report = json.loads(bench_file.read_text(encoding="utf-8")) if bench_file.exists() else None

    output_path = Path(args.output) if args.output else (art_dir / "portal_snapshot.json")
    snapshot = export_portal_snapshot(
        output_path,
        mode=run_summary["mode"],
        run_id=run_summary["run_id"],
        versions=run_summary["versions"],
        split_manifest=split_manifest,
        model_reports=model_reports,
        policy_config=policy_config,
        backtest_report=backtest_report,
        ai_eval_report=ai_eval_report,
        benchmark_report=bench_report,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "mode": snapshot["mode"],
                "run_id": snapshot["run_id"],
                "output": str(output_path),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    cfg = Settings.from_env()
    art_dir = Path(args.artifacts_dir) if args.artifacts_dir else cfg.artifacts_dir
    mode = args.mode or cfg.default_mode
    bundle_dir = resolve_latest_bundle_dir(art_dir, mode)
    bundle = load_and_verify_bundle(bundle_dir)

    db_url = args.db_url or cfg.database_url
    repo = PostgresRiskRepository(db_url) if db_url else InMemoryRiskRepository()
    report = run_latency_benchmark(
        bundle,
        repository=repo,
        settings=cfg,
        n_requests=args.requests,
        concurrency=args.concurrency,
        warmup=args.warmup,
    )
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fraud-copilot",
        description="Transaction Fraud Dual-Engine Decisioning & Evidence-Verified AI Copilot CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_mig = sub.add_parser("migrate", help="Run PostgreSQL 18 SQL migrations")
    p_mig.add_argument("--db-url", default=None)
    p_mig.set_defaults(func=_cmd_migrate)

    p_run = sub.add_parser("run-all", help="Run complete ingest->replay->train->policy->backtest->eval->portal pipeline")
    mode_grp = p_run.add_mutually_exclusive_group()
    mode_grp.add_argument("--demo", action="store_true", help="Run synthetic 12,000-row demo pipeline (default)")
    mode_grp.add_argument("--full", action="store_true", help="Run full 590,540-row IEEE-CIS pipeline (read-only)")
    p_run.add_argument("--raw-dir", default=None, help="Read-only path to IEEE-CIS data directory (full mode)")
    p_run.add_argument("--artifacts-dir", default=None)
    p_run.add_argument("--db-url", default=None)
    p_run.add_argument("--seed", type=int, default=2026)
    p_run.add_argument("--no-publish-portal", action="store_true")
    p_run.set_defaults(func=_cmd_run_all)

    p_srv = sub.add_parser("serve", help="Start FastAPI scoring & copilot server")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--mode", choices=["demo", "full"], default=None)
    p_srv.add_argument("--artifacts-dir", default=None)
    p_srv.add_argument("--db-url", default=None)
    p_srv.set_defaults(func=_cmd_serve)

    p_eval = sub.add_parser("eval", help="Run frozen 80-case AI evaluation")
    p_eval.add_argument("--mode", choices=["offline", "online"], default="offline")
    p_eval.add_argument("--output", default=None)
    p_eval.set_defaults(func=_cmd_eval)

    p_exp = sub.add_parser("export-portal", help="Export validated portal_snapshot.json from an existing run")
    p_exp.add_argument("--mode", choices=["demo", "full"], default="demo")
    p_exp.add_argument("--run-id", default=None)
    p_exp.add_argument("--artifacts-dir", default=None)
    p_exp.add_argument("--output", default=None)
    p_exp.set_defaults(func=_cmd_export_portal)

    p_bm = sub.add_parser("benchmark", help="Run concurrency latency benchmark (10 workers x 1,000 requests)")
    p_bm.add_argument("--mode", choices=["demo", "full"], default="demo")
    p_bm.add_argument("--requests", type=int, default=1000)
    p_bm.add_argument("--concurrency", type=int, default=10)
    p_bm.add_argument("--warmup", type=int, default=30)
    p_bm.add_argument("--artifacts-dir", default=None)
    p_bm.add_argument("--db-url", default=None)
    p_bm.add_argument("--output", default=None)
    p_bm.set_defaults(func=_cmd_benchmark)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
