"""CLI to generate multi-capacity strategy trade-offs, cost sensitivity CSV, review queue CSV, and Markdown report."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from fraud.config import Settings
from fraud.features.replay import FEATURE_COLUMNS, replay_causal_features
from fraud.ingest.loader import generate_demo_dataset, load_full_ieee
from fraud.models.bundle import load_and_verify_bundle
from fraud.models.trainer import predict_lgb_raw_margin
from fraud.pipeline import resolve_latest_bundle_dir
from fraud.policy.strategy_tradeoffs import (
    build_review_queue_and_error_cases,
    render_tradeoff_markdown_report,
    simulate_strategy_tradeoffs,
)


def _verify_against_backtest_report(
    result_op_df,
    backtest_report_path: Path,
) -> dict[str, object]:
    """Cross-check recomputed blind-test counts against frozen backtest_report.json to prevent drift."""
    if not backtest_report_path.exists():
        return {"verified": False, "reason": "backtest_report_not_found"}

    bt = json.loads(backtest_report_path.read_text(encoding="utf-8"))
    ref_1pct = next(
        (
            r
            for r in bt.get("by_engine_budget", [])
            if r.get("budget") == 0.01 and r.get("engine") == "dual_engine"
        ),
        None,
    )
    if ref_1pct is None:
        return {"verified": False, "reason": "dual_engine_1pct_not_found"}

    cur = result_op_df[
        (result_op_df["time_scope"] == "ALL_BLIND_5_6")
        & (result_op_df["capacity_pct"] == 1.0)
        & (result_op_df["strategy"] == "dual_engine_model_plus_r09")
    ].iloc[0]

    int_checks = {
        "total_tx": (int(cur["total_tx"]), int(ref_1pct["total_tx"])),
        "total_fraud": (int(cur["total_fraud"]), int(ref_1pct["total_fraud"])),
        "review_count": (int(cur["review_count"]), int(ref_1pct["review_count"])),
        "review_fraud_count": (
            int(cur["review_fraud_count"]),
            int(ref_1pct["review_fraud_count"]),
        ),
    }
    mismatches: dict[str, tuple[object, object]] = {
        k: v for k, v in int_checks.items() if v[0] != v[1]
    }
    cur_amt = round(float(cur["review_fraud_amt_proxy"]), 2)
    ref_amt = round(float(ref_1pct["review_fraud_amt"]), 2)
    if abs(cur_amt - ref_amt) > 0.05:
        mismatches["review_fraud_amt"] = (cur_amt, ref_amt)
    if mismatches:
        raise RuntimeError(
            f"Blind-test replay drifted from frozen backtest_report.json: {mismatches}"
        )
    return {
        "verified": True,
        "checked_fields": [*int_checks.keys(), "review_fraud_amt"],
        "review_fraud_amt_diff": round(cur_amt - ref_amt, 4),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute fraud strategy cost-capacity trade-offs and export CSV/Markdown deliverables."
    )
    parser.add_argument("--mode", choices=["full", "demo"], default="full")
    parser.add_argument("--raw-dir", default=None, help="Read-only path to IEEE-CIS data directory")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument(
        "--sensitivity-csv",
        default="artifacts/policy_cost_capacity_sensitivity.csv",
    )
    parser.add_argument(
        "--queue-csv",
        default="artifacts/review_queue_and_error_cases_sample.csv",
    )
    parser.add_argument(
        "--report-md",
        default="reports/fraud_strategy_tradeoff_report.md",
    )
    parser.add_argument("--queue-capacity", type=float, default=0.01)
    parser.add_argument("--top-queue-n", type=int, default=30)
    parser.add_argument("--fp-n", type=int, default=25)
    parser.add_argument("--fn-n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = Settings.from_env()
    artifacts_dir = Path(args.artifacts_dir)

    bundle_dir = resolve_latest_bundle_dir(artifacts_dir, args.mode)
    bundle = load_and_verify_bundle(bundle_dir)
    run_dir = bundle_dir.parent

    if args.mode == "full":
        raw_dir = Path(args.raw_dir) if args.raw_dir else cfg.raw_data_dir
        ingest = load_full_ieee(raw_dir)
    else:
        ingest = generate_demo_dataset(n_rows=12_000, seed=args.seed)

    features_df = replay_causal_features(ingest.df, cfg.hash_secret)
    blind_mask = ingest.masks["blind_test"]
    blind_df = ingest.df.loc[blind_mask].reset_index(drop=True)
    blind_features_df = features_df.loc[blind_mask].reset_index(drop=True)

    X_blind = blind_features_df[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    raw_margins = predict_lgb_raw_margin(bundle.lgb_model, X_blind)
    blind_calibrated_pd = bundle.lgb_calibrator.predict_proba(raw_margins)

    result = simulate_strategy_tradeoffs(
        blind_df,
        blind_features_df,
        blind_calibrated_pd,
        bundle.policy_config,
    )
    verify_status = _verify_against_backtest_report(
        result.operating_summary_df,
        run_dir / "backtest_report.json",
    )

    queue_df = build_review_queue_and_error_cases(
        blind_df,
        blind_features_df,
        blind_calibrated_pd,
        bundle.policy_config,
        capacity=args.queue_capacity,
        top_queue_n=args.top_queue_n,
        fp_n=args.fp_n,
        fn_n=args.fn_n,
    )

    sensitivity_path = Path(args.sensitivity_csv)
    queue_path = Path(args.queue_csv)
    report_path = Path(args.report_md)

    sensitivity_path.parent.mkdir(parents=True, exist_ok=True)
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    result.sensitivity_df.to_csv(sensitivity_path, index=False, encoding="utf-8")
    queue_df.to_csv(queue_path, index=False, encoding="utf-8")

    md_text = render_tradeoff_markdown_report(
        result,
        queue_df,
        run_id=bundle.run_id,
        policy_version=bundle.policy_version,
        bundle_version=bundle.bundle_version,
        mode=args.mode,
        sensitivity_csv_rel=sensitivity_path.as_posix(),
        queue_csv_rel=queue_path.as_posix(),
    )
    report_path.write_text(md_text + "\n", encoding="utf-8")

    summary = {
        "status": "ok",
        "mode": args.mode,
        "run_id": bundle.run_id,
        "policy_version": bundle.policy_version,
        "backtest_cross_check": verify_status,
        "blind_test_rows": result.total_blind_tx,
        "blind_test_frauds": result.total_blind_fraud,
        "sensitivity_rows": int(len(result.sensitivity_df)),
        "review_queue_cases": int(len(queue_df)),
        "outputs": {
            "sensitivity_csv": sensitivity_path.as_posix(),
            "queue_csv": queue_path.as_posix(),
            "report_md": report_path.as_posix(),
        },
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
