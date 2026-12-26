"""Shared pytest fixtures for fast, deterministic testing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fraud.config import Settings, compute_code_digest
from fraud.features.replay import FEATURE_COLUMNS, replay_causal_features
from fraud.ingest.loader import generate_demo_dataset
from fraud.models.bundle import ModelBundle, load_and_verify_bundle, save_model_bundle
from fraud.models.trainer import train_dual_models
from fraud.policy.rules import compile_and_gate_policy


@pytest.fixture(scope="session")
def test_settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    art_dir = tmp_path_factory.mktemp("artifacts")
    return Settings(
        database_url=None,
        hash_secret="pytest-deterministic-hmac-secret",
        artifacts_dir=art_dir,
        raw_data_dir=Path("../fraud-risk-analysis/data/ieee"),
        default_mode="demo",
        online_llm_authorized=False,
    )


@pytest.fixture(scope="session")
def trained_demo_bundle(
    test_settings: Settings,
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[ModelBundle, Path]:
    """Train a compact deterministic demo model bundle once per test session (~2-3s)."""
    ingest = generate_demo_dataset(n_rows=3_500, seed=2026)
    features_df = replay_causal_features(ingest.df, test_settings.hash_secret)
    X = features_df[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    y = ingest.df["isFraud"].to_numpy(dtype=np.int64)

    art = train_dual_models(X, y, ingest.masks, seed=2026, mode="demo")
    policy_cfg = compile_and_gate_policy(
        features_df.loc[ingest.masks["train_full"]],
        features_df.loc[ingest.masks["policy"]],
        y[ingest.masks["policy"]],
        art.lgb_calibrated_pd[ingest.masks["policy"]],
        mode="demo",
    )

    bundle_dir = tmp_path_factory.mktemp("bundle")
    save_model_bundle(
        bundle_dir,
        mode="demo",
        run_id="pytest_demo_run",
        lgb_model=art.lgb_model,
        xgb_model=art.xgb_model,
        lgb_calibrator=art.lgb_calibrator,
        xgb_calibrator=art.xgb_calibrator,
        policy_config=policy_cfg,
        input_digest=ingest.input_digest,
        split_digest=ingest.split_manifest["split_digest"],
        code_digest=compute_code_digest(),
        seed=2026,
    )
    bundle = load_and_verify_bundle(bundle_dir)
    return bundle, bundle_dir
