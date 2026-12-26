"""Read-only IEEE-CIS ingestion, deterministic demo synthesis, and frozen temporal splits."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraud.config import sha256_json

REQUIRED_COLUMNS: tuple[str, ...] = (
    "TransactionID",
    "TransactionDT",
    "TransactionAmt",
    "card1",
    "P_emaildomain",
    "DeviceInfo",
    "addr1",
    "isFraud",
)

FULL_EXPECTED_ROWS = 590_540
FULL_EXPECTED_DAYS = 182
FULL_EXPECTED_BLOCKS = (0, 1, 2, 3, 4, 5, 6)
BLOCK_DAYS = 26
MATURITY_DAYS = 7
MATURITY_SECONDS = MATURITY_DAYS * 86_400


class DataValidationError(ValueError):
    """Raised when input data violates schema, integrity, or full-mode acceptance contracts."""


@dataclass
class IngestResult:
    df: pd.DataFrame
    mode: str
    input_digest: str
    split_manifest: dict[str, Any]
    masks: dict[str, np.ndarray]
    source_kind: str
    seed: int | None = None


def _compute_dataframe_digest(df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    h.update(f"rows={len(df)}".encode())
    h.update(b"\0")
    for col in REQUIRED_COLUMNS:
        series = df[col]
        h.update(col.encode("utf-8"))
        h.update(b":")
        if pd.api.types.is_numeric_dtype(series):
            arr = np.nan_to_num(series.to_numpy(dtype=np.float64, copy=False), nan=-999999.0)
            h.update(hashlib.sha256(arr.tobytes()).digest())
        else:
            vals = series.astype(object).where(series.notna(), "<NA>").astype(str).to_numpy()
            sample_hash = hashlib.sha256("\n".join(vals[:5000]).encode("utf-8")).digest()
            tail_hash = hashlib.sha256("\n".join(vals[-5000:]).encode("utf-8")).digest()
            null_count = int(series.isna().sum())
            h.update(sample_hash)
            h.update(tail_hash)
            h.update(f"nulls={null_count}".encode())
    return h.hexdigest()


def validate_transactions_df(df: pd.DataFrame, *, strict_full: bool = False) -> dict[str, Any]:
    """Validate schema, non-null core keys, finite non-negative amounts, binary labels, and full-mode gates."""
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise DataValidationError(f"Missing required columns: {missing_cols}")

    if len(df) == 0:
        raise DataValidationError("Input dataset is empty")

    for col in ("TransactionID", "TransactionDT", "TransactionAmt", "isFraud"):
        null_cnt = int(df[col].isna().sum())
        if null_cnt > 0:
            raise DataValidationError(f"Column {col} contains {null_cnt} null values")

    tx_ids = df["TransactionID"]
    if not tx_ids.is_unique:
        dup_cnt = int(tx_ids.duplicated().sum())
        raise DataValidationError(f"TransactionID is not unique ({dup_cnt} duplicates)")

    tx_dt = pd.to_numeric(df["TransactionDT"], errors="coerce")
    if tx_dt.isna().any() or not np.isfinite(tx_dt.to_numpy(dtype=np.float64)).all():
        raise DataValidationError("TransactionDT contains non-numeric or non-finite values")
    if (tx_dt < 0).any():
        raise DataValidationError("TransactionDT must be non-negative")

    amt = pd.to_numeric(df["TransactionAmt"], errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(amt).all():
        raise DataValidationError("TransactionAmt contains NaN or infinite values")
    if (amt < 0).any():
        raise DataValidationError("TransactionAmt contains negative values")

    y = pd.to_numeric(df["isFraud"], errors="coerce")
    if y.isna().any():
        raise DataValidationError("isFraud contains non-numeric values")
    unique_y = set(y.astype(np.int64).unique().tolist())
    if not unique_y.issubset({0, 1}):
        raise DataValidationError(f"isFraud must be binary {{0, 1}}, found {sorted(unique_y)}")

    t0 = int(tx_dt.min())
    days = ((tx_dt.astype(np.int64) - t0) // 86_400).to_numpy(dtype=np.int64)
    blocks = (days // BLOCK_DAYS).astype(np.int64)
    day_span = int(days.max() - days.min() + 1)
    distinct_days = int(np.unique(days).size)
    present_blocks = tuple(sorted(int(b) for b in np.unique(blocks)))

    if strict_full:
        diffs: list[str] = []
        if len(df) != FULL_EXPECTED_ROWS:
            diffs.append(f"row_count={len(df)} (expected {FULL_EXPECTED_ROWS})")
        if day_span != FULL_EXPECTED_DAYS or distinct_days != FULL_EXPECTED_DAYS:
            diffs.append(
                f"day_span={day_span}, distinct_days={distinct_days} (expected {FULL_EXPECTED_DAYS})"
            )
        if present_blocks != FULL_EXPECTED_BLOCKS:
            diffs.append(f"blocks={present_blocks} (expected {FULL_EXPECTED_BLOCKS})")
        if diffs:
            raise DataValidationError("Full IEEE-CIS acceptance gate failed: " + "; ".join(diffs))

    return {
        "row_count": int(len(df)),
        "t0": t0,
        "tmax": int(tx_dt.max()),
        "day_span": day_span,
        "distinct_days": distinct_days,
        "present_blocks": list(present_blocks),
        "fraud_count": int(y.astype(np.int64).sum()),
        "fraud_rate": float(y.astype(np.int64).mean()),
    }


def build_temporal_splits(
    df: pd.DataFrame,
    *,
    maturity_days: int = MATURITY_DAYS,
    actual_arrival_col: str | None = None,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, Any]]:
    """Sort strictly by (TransactionDT, TransactionID) and freeze temporal splits with maturity gates."""
    maturity_sec = maturity_days * 86_400
    work = df.loc[:, list(REQUIRED_COLUMNS)].copy()
    if actual_arrival_col and actual_arrival_col in df.columns:
        work[actual_arrival_col] = df[actual_arrival_col].to_numpy()

    work["TransactionID"] = work["TransactionID"].astype(np.int64)
    work["TransactionDT"] = work["TransactionDT"].astype(np.int64)
    work["TransactionAmt"] = work["TransactionAmt"].astype(np.float64)
    work["isFraud"] = work["isFraud"].astype(np.int8)

    work.sort_values(
        by=["TransactionDT", "TransactionID"],
        ascending=[True, True],
        kind="mergesort",
        inplace=True,
    )
    work.reset_index(drop=True, inplace=True)

    t = work["TransactionDT"].to_numpy(dtype=np.int64)
    t0 = int(t[0])
    day = (t - t0) // 86_400
    block = day // BLOCK_DAYS

    simulated_avail = t + maturity_sec
    if actual_arrival_col and actual_arrival_col in work.columns:
        actual = work[actual_arrival_col].to_numpy(dtype=np.int64)
        available_at = np.maximum(simulated_avail, actual)
    else:
        available_at = simulated_avail

    work["day"] = day.astype(np.int32)
    work["block"] = block.astype(np.int16)
    work["available_at"] = available_at.astype(np.int64)

    block3_start_ts = t0 + 3 * BLOCK_DAYS * 86_400
    block4_start_ts = t0 + 4 * BLOCK_DAYS * 86_400
    block5_start_ts = t0 + 5 * BLOCK_DAYS * 86_400

    day_in_block4 = day - 4 * BLOCK_DAYS

    # Block 0-3 training with maturity checks at every boundary
    fit_mask = (block <= 2) & (available_at < block3_start_ts)
    val_mask = (block == 3) & (available_at < block4_start_ts)
    train_full_mask = (block <= 3) & (available_at < block4_start_ts)

    # Block 4: first 10 days (0..9) calibration, next 9 days (10..18, end of day 19) policy/rules,
    # final 7 days (19..25) maturity buffer. Both calib and policy enforce available_at < block5_start_ts.
    calib_mask = (block == 4) & (day_in_block4 >= 0) & (day_in_block4 <= 9) & (available_at < block5_start_ts)
    policy_mask = (block == 4) & (day_in_block4 >= 10) & (day_in_block4 <= 18) & (available_at < block5_start_ts)
    buffer_mask = (block == 4) & (day_in_block4 >= 19)

    # Block 5-6 out-of-sample blind test
    blind_test_mask = block >= 5

    # Mutual exclusivity check between calibration and policy subsets
    if np.any(calib_mask & policy_mask):
        raise DataValidationError("Calibration and policy subsets must be mutually exclusive")

    masks = {
        "fit": fit_mask,
        "val": val_mask,
        "train_full": train_full_mask,
        "calib": calib_mask,
        "policy": policy_mask,
        "buffer": buffer_mask,
        "blind_test": blind_test_mask,
    }

    y = work["isFraud"].to_numpy(dtype=np.int64)
    block_dist: list[dict[str, Any]] = []
    for b in sorted(int(v) for v in np.unique(block)):
        bm = block == b
        cnt = int(bm.sum())
        frauds = int(y[bm].sum())
        block_dist.append(
            {
                "block": b,
                "day_start": int(day[bm].min()),
                "day_end": int(day[bm].max()),
                "row_count": cnt,
                "fraud_count": frauds,
                "fraud_rate": round(frauds / cnt, 6) if cnt > 0 else None,
            }
        )

    split_summary = {}
    for name, mask in masks.items():
        cnt = int(mask.sum())
        frauds = int(y[mask].sum())
        split_summary[name] = {
            "row_count": cnt,
            "fraud_count": frauds,
            "fraud_rate": round(frauds / cnt, 6) if cnt > 0 else None,
        }

    manifest: dict[str, Any] = {
        "t0": t0,
        "tmax": int(t[-1]),
        "row_count": int(len(work)),
        "day_count": int(day.max() - day.min() + 1),
        "distinct_days": int(np.unique(day).size),
        "block_days": BLOCK_DAYS,
        "maturity_days": maturity_days,
        "maturity_seconds": maturity_sec,
        "boundaries": {
            "block3_start_ts": block3_start_ts,
            "block4_start_ts": block4_start_ts,
            "block5_start_ts": block5_start_ts,
        },
        "block_distribution": block_dist,
        "split_summary": split_summary,
    }
    manifest["split_digest"] = sha256_json(manifest)
    return work, masks, manifest


def load_full_ieee(raw_dir: Path) -> IngestResult:
    """Strictly read-only ingestion of the full IEEE-CIS dataset (590,540 rows, 182 days, Blocks 0-6)."""
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Full IEEE-CIS directory does not exist: {raw_path}. Refusing to fallback to demo mode."
        )

    tx_csv = raw_path / "train_transaction.csv"
    id_csv = raw_path / "train_identity.csv"
    parquet_path = raw_path / "transactions.parquet"

    if tx_csv.exists() and id_csv.exists():
        tx_cols = [
            "TransactionID",
            "TransactionDT",
            "TransactionAmt",
            "card1",
            "P_emaildomain",
            "addr1",
            "isFraud",
        ]
        tx_df = pd.read_csv(tx_csv, usecols=tx_cols)
        id_df = pd.read_csv(id_csv, usecols=["TransactionID", "DeviceInfo"])

        if not tx_df["TransactionID"].is_unique:
            raise DataValidationError("train_transaction.csv has duplicate TransactionID")
        if not id_df["TransactionID"].is_unique:
            raise DataValidationError("train_identity.csv has duplicate TransactionID")

        df = tx_df.merge(id_df, on="TransactionID", how="left", validate="one_to_one")
        source_kind = "csv_left_join"
    elif parquet_path.exists():
        df = pd.read_parquet(parquet_path, columns=list(REQUIRED_COLUMNS))
        source_kind = "transactions_parquet"
    else:
        raise FileNotFoundError(
            f"Neither train_transaction.csv+train_identity.csv nor transactions.parquet found in {raw_path}."
        )

    validate_transactions_df(df, strict_full=True)
    sorted_df, masks, split_manifest = build_temporal_splits(df, maturity_days=MATURITY_DAYS)
    input_digest = _compute_dataframe_digest(sorted_df)
    return IngestResult(
        df=sorted_df,
        mode="full",
        input_digest=input_digest,
        split_manifest=split_manifest,
        masks=masks,
        source_kind=source_kind,
        seed=None,
    )


def generate_demo_dataset(
    n_rows: int = 12_000,
    seed: int = 2026,
    save_separate_dir: Path | None = None,
) -> IngestResult:
    """Generate a deterministic 12,000-row synthetic transaction dataset spanning 182 days (Blocks 0-6).

    Covers repeated entities, same-second transaction bursts, cold-start entities, and missing
    device/email/address values. Samples transactions and latent risk first, then binary labels.
    """
    rng = np.random.default_rng(seed)
    t0 = 86_400
    total_days = 182

    # Ensure every day 0..181 has transactions, plus random spread across 182 days
    base_days = np.arange(total_days, dtype=np.int64)
    rem_days = rng.integers(0, total_days, size=n_rows - total_days, dtype=np.int64)
    days = np.concatenate([base_days, rem_days])
    rng.shuffle(days)
    sec_in_day = rng.integers(0, 86_400, size=n_rows, dtype=np.int64)
    tx_dt = t0 + days * 86_400 + sec_in_day

    # Inject explicit same-second transaction bursts (~3% of rows)
    n_same_sec = max(120, n_rows // 35)
    burst_targets = rng.choice(n_rows, size=n_same_sec, replace=False)
    for idx in burst_targets:
        if idx > 0:
            tx_dt[idx] = tx_dt[idx - 1]

    # Pools of entities: normal, high-velocity, fraud-ring, and cold-start
    normal_cards = np.arange(1000, 1550)
    ring_cards = np.arange(9000, 9005)  # 5 compromised cards creating realistic 1d/7d/30d bursts
    cold_cards = np.arange(50000, 50000 + n_rows // 6)

    normal_emails = np.array(
        [
            "gmail.com",
            "yahoo.com",
            "outlook.com",
            "hotmail.com",
            "icloud.com",
            "aol.com",
            "protonmail.com",
            "live.com",
        ]
    )
    ring_emails = np.array(["fastmail-risk.net", "tempmail-x.org"])

    normal_devices = np.array(
        [
            "Windows",
            "iOS Device",
            "MacOS",
            "SAMSUNG SM-G960U",
            "Pixel 7",
            "Trident/7.0",
            "Linux x86_64",
        ]
    )
    ring_devices = np.array(["Emulator-X99", "BotRig-V4"])

    normal_addrs = np.arange(100, 420)
    ring_addrs = np.array([991, 992])

    # Latent regime per transaction:
    # 0 = normal (~85%), 1 = high-risk ring (~10%), 2 = cold-start (~5%)
    regime = rng.choice([0, 1, 2], size=n_rows, p=[0.85, 0.10, 0.05])

    card1 = np.empty(n_rows, dtype=object)
    p_email = np.empty(n_rows, dtype=object)
    device = np.empty(n_rows, dtype=object)
    addr1 = np.empty(n_rows, dtype=object)
    amt = np.empty(n_rows, dtype=np.float64)
    latent_logit = np.full(n_rows, -4.2, dtype=np.float64)

    # Normal transactions
    m0 = regime == 0
    c0 = int(m0.sum())
    card1[m0] = rng.choice(normal_cards, size=c0).astype(float)
    p_email[m0] = rng.choice(normal_emails, size=c0)
    device[m0] = rng.choice(normal_devices, size=c0)
    addr1[m0] = rng.choice(normal_addrs, size=c0).astype(float)
    amt[m0] = np.round(np.clip(rng.lognormal(mean=4.0, sigma=0.75, size=c0), 1.0, 2500.0), 2)
    latent_logit[m0] += 0.35 * (amt[m0] > 350.0)

    # High-risk ring transactions (clustered in bursts across ~30 active days so Block 4 & 5-6 see real triggers)
    m1 = regime == 1
    c1 = int(m1.sum())
    ring_active_days = np.unique(
        np.concatenate([np.arange(15, 180, 6), np.array([115, 117, 119, 121])])
    )
    chosen_days = rng.choice(ring_active_days, size=c1)
    tx_dt[m1] = t0 + chosen_days * 86_400 + rng.integers(0, 3600, size=c1)
    card1[m1] = rng.choice(ring_cards, size=c1).astype(float)
    p_email[m1] = rng.choice(ring_emails, size=c1)
    device[m1] = rng.choice(ring_devices, size=c1)
    addr1[m1] = rng.choice(ring_addrs, size=c1).astype(float)
    amt[m1] = np.round(np.clip(rng.lognormal(mean=5.8, sigma=0.65, size=c1), 15.0, 5000.0), 2)
    latent_logit[m1] = 2.6 + 0.8 * (amt[m1] > 400.0)

    # Cold-start transactions
    m2 = regime == 2
    c2 = int(m2.sum())
    card1[m2] = rng.choice(cold_cards, size=c2, replace=True).astype(float)
    p_email[m2] = rng.choice(np.concatenate([normal_emails, ring_emails]), size=c2)
    device[m2] = rng.choice(normal_devices, size=c2)
    addr1[m2] = rng.choice(normal_addrs, size=c2).astype(float)
    amt[m2] = np.round(np.clip(rng.lognormal(mean=4.4, sigma=0.9, size=c2), 2.0, 3500.0), 2)
    latent_logit[m2] = -2.4 + 0.9 * (amt[m2] > 500.0)

    # Inject realistic missingness (especially DeviceInfo, keeping ring devices mostly visible so R02/R03/R05/R09 trigger)
    dev_missing = (regime != 1) & (rng.random(n_rows) < 0.40)
    email_missing = (regime != 1) & (rng.random(n_rows) < 0.15)
    addr_missing = (regime != 1) & (rng.random(n_rows) < 0.10)
    card_missing = (regime == 2) & (rng.random(n_rows) < 0.08)

    device[dev_missing] = None
    p_email[email_missing] = None
    addr1[addr_missing] = np.nan
    card1[card_missing] = np.nan

    # Draw binary labels from latent risk probability
    prob = 1.0 / (1.0 + np.exp(-latent_logit))
    is_fraud = (rng.random(n_rows) < prob).astype(np.int8)

    tx_ids = np.arange(3_000_000, 3_000_000 + n_rows, dtype=np.int64)

    features_df = pd.DataFrame(
        {
            "TransactionID": tx_ids,
            "TransactionDT": tx_dt.astype(np.int64),
            "TransactionAmt": amt.astype(np.float64),
            "card1": card1,
            "P_emaildomain": p_email,
            "DeviceInfo": device,
            "addr1": addr1,
        }
    )
    labels_df = pd.DataFrame(
        {
            "TransactionID": tx_ids,
            "isFraud": is_fraud,
        }
    )

    if save_separate_dir is not None:
        save_separate_dir.mkdir(parents=True, exist_ok=True)
        features_df.to_parquet(save_separate_dir / "demo_features.parquet", index=False)
        labels_df.to_parquet(save_separate_dir / "demo_labels.parquet", index=False)

    df = features_df.merge(labels_df, on="TransactionID", how="inner", validate="one_to_one")
    validate_transactions_df(df, strict_full=False)
    sorted_df, masks, split_manifest = build_temporal_splits(df, maturity_days=MATURITY_DAYS)
    input_digest = _compute_dataframe_digest(sorted_df)

    return IngestResult(
        df=sorted_df,
        mode="demo",
        input_digest=input_digest,
        split_manifest=split_manifest,
        masks=masks,
        source_kind="synthetic_demo",
        seed=seed,
    )
