"""Temporal leakage invariance, exact window/maturity boundaries, online/offline parity, and bundle integrity."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraud.features.entities import EntityHasher
from fraud.features.replay import (
    FEATURE_COLUMNS,
    MATURE_PRIOR_RATE,
    OnlineFeatureComputer,
    replay_causal_features,
)
from fraud.ingest.loader import (
    DataValidationError,
    build_temporal_splits,
    generate_demo_dataset,
    validate_transactions_df,
)
from fraud.models.bundle import BundleIntegrityError, load_and_verify_bundle
from fraud.store.repository import AuditRecord, InMemoryRiskRepository


def test_exact_7d_window_and_maturity_boundary_fixture() -> None:
    """Section 3 fixture: t=700000, prior tx at 95200 is inside 7d window but matures only at t=700001."""
    df = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3],
            "TransactionDT": [95_200, 700_000, 700_001],
            "TransactionAmt": [100.0, 200.0, 300.0],
            "card1": [4242, 4242, 4242],
            "P_emaildomain": ["a.com", "a.com", "a.com"],
            "DeviceInfo": ["dev1", "dev1", "dev1"],
            "addr1": [101, 101, 101],
            "isFraud": [1, 0, 0],
        }
    )
    feats = replay_causal_features(df, hash_secret="boundary-secret")

    # Row 0 (t=95200): cold start
    assert feats.loc[0, "card_n7"] == 0.0
    assert feats.loc[0, "card_mature_n"] == 0.0
    assert pytest.approx(feats.loc[0, "card_mature_rate"]) == MATURE_PRIOR_RATE

    # Row 1 (t=700000): 95200 == 700000 - 604800 -> INCLUDED in 7d window, NOT yet mature (available_at=700000 is not < 700000)
    assert feats.loc[1, "card_n7"] == 1.0
    assert feats.loc[1, "card_sum7"] == 100.0
    assert feats.loc[1, "card_mature_n"] == 0.0
    assert pytest.approx(feats.loc[1, "card_mature_rate"]) == MATURE_PRIOR_RATE

    # Row 2 (t=700001): 95200 < 700001 - 604800 -> EXPIRED from 7d window (only row 1 at 700000 remains),
    # AND row 0 label IS NOW MATURE (available_at=700000 < 700001)!
    assert feats.loc[2, "card_n7"] == 1.0
    assert feats.loc[2, "card_sum7"] == 200.0
    assert feats.loc[2, "card_n1"] == 1.0
    assert feats.loc[2, "card_mature_n"] == 1.0
    expected_rate = (1.0 + 20.0 * 0.03) / (1.0 + 20.0)
    assert pytest.approx(feats.loc[2, "card_mature_rate"], rel=1e-9) == expected_rate


def test_1d_window_half_open_boundaries() -> None:
    """Verify [t - 86400, t) left-closed right-open 1-day window endpoints."""
    df = pd.DataFrame(
        {
            "TransactionID": [10, 11, 12],
            "TransactionDT": [100_000, 186_400, 186_401],
            "TransactionAmt": [50.0, 60.0, 70.0],
            "card1": [777, 777, 777],
            "P_emaildomain": [None, None, None],
            "DeviceInfo": [None, None, None],
            "addr1": [None, None, None],
            "isFraud": [0, 0, 0],
        }
    )
    feats = replay_causal_features(df, hash_secret="1d-secret")
    assert feats.loc[1, "card_n1"] == 1.0  # 100000 >= 186400 - 86400
    assert feats.loc[1, "card_sum1"] == 50.0
    assert feats.loc[2, "card_n1"] == 1.0  # 100000 expired (< 100001), 186400 included
    assert feats.loc[2, "card_sum1"] == 60.0


def test_future_same_second_and_immature_label_tampering_invariance() -> None:
    """Tampering future amount, same-second sibling, or immature labels MUST NOT change past features."""
    base = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4, 5, 6],
            "TransactionDT": [100_000, 100_500, 200_000, 200_000, 200_001, 500_000],
            "TransactionAmt": [40.0, 80.0, 120.0, 250.0, 90.0, 600.0],
            "card1": [9001, 9001, 9001, 9001, 9001, 9001],
            "P_emaildomain": ["x.com"] * 6,
            "DeviceInfo": ["win"] * 6,
            "addr1": [300] * 6,
            "isFraud": [0, 1, 0, 1, 0, 1],
        }
    )
    f_orig = replay_causal_features(base, hash_secret="tamper-secret")

    # 1. Verify same-second siblings (indices 2 and 3 at t=200000) see identical past history
    for col in ("card_n1", "card_sum1", "card_n7", "card_sum7", "card_mature_n", "card_mature_rate"):
        assert f_orig.loc[2, col] == f_orig.loc[3, col]
    assert f_orig.loc[2, "card_n1"] == 0.0  # 100000 and 100500 are > 86400s ago
    assert f_orig.loc[2, "card_n7"] == 2.0  # both earlier txs are inside 7d

    # 2. Tamper with row 3 (same-second sibling of row 2) -> row 2 features must remain bit-for-bit identical
    tampered_sibling = base.copy()
    tampered_sibling.loc[3, "TransactionAmt"] = 99999.99
    tampered_sibling.loc[3, "isFraud"] = 0
    f_sib = replay_causal_features(tampered_sibling, hash_secret="tamper-secret")
    np.testing.assert_array_equal(
        f_orig.loc[0:2, list(FEATURE_COLUMNS)].to_numpy(),
        f_sib.loc[0:2, list(FEATURE_COLUMNS)].to_numpy(),
    )

    # 3. Tamper with future row 5 amount and immature labels (rows 0..5 all mature >= 704800 > 500000)
    tampered_future = base.copy()
    tampered_future.loc[5, "TransactionAmt"] = 123456.78
    tampered_future["isFraud"] = 1 - tampered_future["isFraud"]
    f_fut = replay_causal_features(tampered_future, hash_secret="tamper-secret")
    np.testing.assert_array_equal(
        f_orig.loc[0:4, list(FEATURE_COLUMNS)].to_numpy(),
        f_fut.loc[0:4, list(FEATURE_COLUMNS)].to_numpy(),
    )


def test_missing_entities_never_bucketed_together() -> None:
    """Missing values across rows must never accumulate velocity or mature rate across transactions."""
    df = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3],
            "TransactionDT": [100_000, 100_010, 900_000],
            "TransactionAmt": [50.0, 100.0, 200.0],
            "card1": [np.nan, None, ""],
            "P_emaildomain": [None, "NaN", "   "],
            "DeviceInfo": [None, None, "null"],
            "addr1": [np.nan, np.nan, None],
            "isFraud": [1, 1, 0],
        }
    )
    feats = replay_causal_features(df, hash_secret="missing-secret")
    for et in ("card", "email", "device", "addr"):
        assert (feats[f"{et}_missing"] == 1.0).all()
        assert (feats[f"{et}_n1"] == 0.0).all()
        assert (feats[f"{et}_n7"] == 0.0).all()
        assert (feats[f"{et}_z7"] == 0.0).all()
        assert (feats[f"{et}_z7_valid"] == 0.0).all()
        assert (feats[f"{et}_mature_n"] == 0.0).all()
        assert np.allclose(feats[f"{et}_mature_rate"], MATURE_PRIOR_RATE)


def test_online_repository_matches_batch_replay_exactly() -> None:
    """Online sequential scoring with InMemoryRiskRepository must match batch replay bit-for-bit."""
    secret = "parity-secret"
    df = pd.DataFrame(
        {
            "TransactionID": [101, 102, 103, 104, 105, 106],
            "TransactionDT": [95_200, 95_200, 95_300, 700_000, 700_001, 700_050],
            "TransactionAmt": [50.0, 150.0, 200.0, 120.0, 310.0, 80.0],
            "card1": [555, 555, 555, 555, 555, 555],
            "P_emaildomain": ["g.com", "g.com", None, "g.com", "g.com", "g.com"],
            "DeviceInfo": ["iOS", "iOS", "iOS", None, "iOS", "iOS"],
            "addr1": [200, 200, 200, 200, 200, 200],
            "isFraud": [1, 0, 1, 0, 0, 0],
        }
    )
    batch_feats = replay_causal_features(df, hash_secret=secret)

    repo = InMemoryRiskRepository()
    hasher = EntityHasher(secret)

    for idx, row in df.iterrows():
        ekeys = {
            "card": hasher.hash_value("card", row["card1"]),
            "email": hasher.hash_value("email", row["P_emaildomain"]),
            "device": hasher.hash_value("device", row["DeviceInfo"]),
            "addr": hasher.hash_value("addr", row["addr1"]),
        }
        captured_vec = {}

        def _capture(profiles, _row=row, _cap=captured_vec) -> AuditRecord:
            vec, _ = OnlineFeatureComputer.build_feature_vector(
                int(_row["TransactionDT"]), float(_row["TransactionAmt"]), profiles
            )
            _cap["vec"] = vec
            return AuditRecord(
                trace_id=f"trc-{int(_row['TransactionID'])}",
                transaction_id=int(_row["TransactionID"]),
                request_digest=f"dig-{int(_row['TransactionID'])}",
                bundle_version="b1",
                policy_version="p1",
                evidence_digest="e1",
                score=0.1,
                calibrated_pd=0.1,
                rules_hit=[],
                shap_top3=[],
                action="APPROVE",
                feature_asof=int(_row["TransactionDT"]),
                latency_ms=1.0,
                evidence_snapshot={},
                response_payload={},
            )

        repo.score_and_commit(
            transaction_id=int(row["TransactionID"]),
            event_ts=int(row["TransactionDT"]),
            transaction_amt=float(row["TransactionAmt"]),
            entity_keys=ekeys,
            request_digest=f"dig-{int(row['TransactionID'])}",
            input_digest="in",
            mode="demo",
            scorer_fn=_capture,
        )
        # Deliver label with 7d maturity delay
        repo.deliver_label_event(
            int(row["TransactionID"]),
            int(row["isFraud"]),
            int(row["TransactionDT"]) + 604_800,
        )

        expected_vec = batch_feats.loc[idx, list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
        np.testing.assert_allclose(captured_vec["vec"], expected_vec, rtol=1e-10, atol=1e-10)


def test_temporal_splits_and_validation_guards() -> None:
    ingest = generate_demo_dataset(n_rows=1_000, seed=2026)
    assert ingest.split_manifest["day_count"] == 182
    assert len(ingest.split_manifest["block_distribution"]) == 7
    assert not np.any(ingest.masks["calib"] & ingest.masks["policy"])

    # Invalid negative amount must fail validation
    bad_df = ingest.df.copy()
    bad_df.loc[0, "TransactionAmt"] = -1.0
    with pytest.raises(DataValidationError):
        validate_transactions_df(bad_df)

    # Full-mode gate must reject 1,000 rows
    with pytest.raises(DataValidationError):
        validate_transactions_df(ingest.df, strict_full=True)

    # Temporal split respects explicit late actual_arrival_ts
    late_df = ingest.df.copy()
    late_df["actual_arrival_ts"] = late_df["TransactionDT"] + 40 * 86_400
    _, late_masks, _ = build_temporal_splits(late_df, actual_arrival_col="actual_arrival_ts")
    assert late_masks["policy"].sum() == 0  # all Block 4 labels arrived after Block 5 start


def test_bundle_integrity_rejects_tampered_component(
    trained_demo_bundle: tuple,
    tmp_path: Path,
) -> None:
    _, orig_dir = trained_demo_bundle
    copy_dir = tmp_path / "tampered_bundle"
    shutil.copytree(orig_dir, copy_dir)

    # Tamper with policy.json -> load_and_verify_bundle MUST refuse
    pol_path = copy_dir / "policy.json"
    pol = json.loads(pol_path.read_text(encoding="utf-8"))
    pol["tau"] = 0.0001
    pol_path.write_text(json.dumps(pol), encoding="utf-8")

    with pytest.raises(BundleIntegrityError):
        load_and_verify_bundle(copy_dir)


def test_shap_explainer_matches_tree_explainer_raw_margin(
    trained_demo_bundle: tuple,
) -> None:
    bundle, _ = trained_demo_bundle
    vec = np.zeros(len(FEATURE_COLUMNS), dtype=np.float64)
    vec[0] = 250.0
    vec[1] = np.log1p(250.0)
    res = bundle.shap_explainer.explain_single(vec, top_k=3)
    mat = bundle.shap_explainer._extract_matrix(vec.reshape(1, -1))[0]
    top_feat = res["shap_top3"][0]["feature"]
    feat_idx = list(FEATURE_COLUMNS).index(top_feat)
    assert pytest.approx(res["shap_top3"][0]["contribution"], abs=1e-5) == float(mat[feat_idx])
    assert pytest.approx(res["base_value"], abs=1e-5) == bundle.shap_explainer.base_value
