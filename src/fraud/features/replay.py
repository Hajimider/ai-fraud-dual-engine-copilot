"""High-performance O(N) causal feature replay and point-in-time online feature computation.

Strict temporal guarantees:
- Windows are strictly half-open [t - W, t) for W in {86400, 604800}.
- Mature fraud rate uses 30-day history [t - 2592000, t) with available_at < t and prior (bad + 20*0.03)/(n + 20).
- Same-second transactions share the exact same past-only snapshot, then flush together.
- Missing entities never aggregate into a common bucket.
"""

from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from fraud.features.entities import ENTITY_RAW_COLUMNS, ENTITY_TYPES, EntityHasher

WINDOW_1D_SECONDS = 86_400
WINDOW_7D_SECONDS = 604_800
WINDOW_30D_SECONDS = 30 * 86_400
MATURE_PRIOR_ALPHA = 20.0
MATURE_PRIOR_RATE = 0.03
MATURE_PRIOR_BAD = MATURE_PRIOR_ALPHA * MATURE_PRIOR_RATE  # 0.6

BASE_FEATURE_COLUMNS: tuple[str, ...] = (
    "transaction_amt",
    "log1p_amt",
    "amt_decimal",
    "hour_sin",
    "hour_cos",
)

PER_ENTITY_SUFFIXES: tuple[str, ...] = (
    "missing",
    "n1",
    "sum1",
    "n7",
    "sum7",
    "mean7",
    "z7",
    "z7_valid",
    "mature_n",
    "mature_rate",
)

FEATURE_COLUMNS: tuple[str, ...] = BASE_FEATURE_COLUMNS + tuple(
    f"{et}_{suffix}" for et in ENTITY_TYPES for suffix in PER_ENTITY_SUFFIXES
)

_TWO_PI_OVER_DAY = 2.0 * math.pi / 86_400.0


def compute_z7(
    amt: float,
    n7: int,
    sum7: float,
    sumsq7: float,
    events_7d: deque[tuple[int, float]] | list[tuple[int, float]] | None = None,
) -> tuple[float, int, float]:
    """Compute (z7, z7_valid, mean7) using population standard deviation."""
    if n7 <= 0:
        return 0.0, 0, 0.0
    mean7 = sum7 / n7
    if n7 < 2:
        return 0.0, 0, mean7
    var7 = (sumsq7 / n7) - (mean7 * mean7)
    if var7 <= 1e-12:
        # Guard against floating-point cancellation when window has <= 256 events
        if events_7d is not None and len(events_7d) == n7 and n7 <= 256:
            exact_mean = sum(a for _, a in events_7d) / n7
            exact_var = sum((a - exact_mean) ** 2 for _, a in events_7d) / n7
            if exact_var <= 1e-12:
                return 0.0, 0, exact_mean
            return (amt - exact_mean) / math.sqrt(exact_var), 1, exact_mean
        return 0.0, 0, mean7
    return (amt - mean7) / math.sqrt(var7), 1, mean7


class _EntityReplayBucket:
    """Compact per-entity O(1)-amortized sliding window & maturity queue."""

    __slots__ = (
        "q1",
        "q7",
        "n1",
        "sum1",
        "sumsq1",
        "n7",
        "sum7",
        "sumsq7",
        "pending_labels",
        "active_mature",
        "mature_n",
        "mature_bad",
        "use_heap",
    )

    def __init__(self, use_heap: bool = False) -> None:
        self.q1: deque[tuple[int, float]] = deque()
        self.q7: deque[tuple[int, float]] = deque()
        self.n1: int = 0
        self.sum1: float = 0.0
        self.sumsq1: float = 0.0
        self.n7: int = 0
        self.sum7: float = 0.0
        self.sumsq7: float = 0.0
        self.pending_labels: Any = [] if use_heap else deque()
        self.active_mature: Any = [] if use_heap else deque()
        self.mature_n: int = 0
        self.mature_bad: int = 0
        self.use_heap: bool = use_heap

    def advance_to(self, t: int) -> None:
        cutoff_1d = t - WINDOW_1D_SECONDS
        q1 = self.q1
        while q1 and q1[0][0] < cutoff_1d:
            _, a = q1.popleft()
            self.n1 -= 1
            self.sum1 -= a
            self.sumsq1 -= a * a
        if self.n1 == 0:
            self.sum1 = 0.0
            self.sumsq1 = 0.0

        cutoff_7d = t - WINDOW_7D_SECONDS
        q7 = self.q7
        while q7 and q7[0][0] < cutoff_7d:
            _, a = q7.popleft()
            self.n7 -= 1
            self.sum7 -= a
            self.sumsq7 -= a * a
        if self.n7 == 0:
            self.sum7 = 0.0
            self.sumsq7 = 0.0

        cutoff_30d = t - WINDOW_30D_SECONDS
        if self.use_heap:
            pl = self.pending_labels
            am = self.active_mature
            while pl and pl[0][0] < t:
                _, ev_ts, y = heapq.heappop(pl)
                if ev_ts >= cutoff_30d:
                    heapq.heappush(am, (ev_ts, y))
                    self.mature_n += 1
                    self.mature_bad += y
            while am and am[0][0] < cutoff_30d:
                _, y = heapq.heappop(am)
                self.mature_n -= 1
                self.mature_bad -= y
        else:
            pl = self.pending_labels
            am = self.active_mature
            while pl and pl[0][0] < t:
                _, ev_ts, y = pl.popleft()
                if ev_ts >= cutoff_30d:
                    am.append((ev_ts, y))
                    self.mature_n += 1
                    self.mature_bad += y
            while am and am[0][0] < cutoff_30d:
                _, y = am.popleft()
                self.mature_n -= 1
                self.mature_bad -= y

    def add_event(self, t: int, amt: float, avail_at: int | None, y: int | None) -> None:
        a2 = amt * amt
        self.q1.append((t, amt))
        self.n1 += 1
        self.sum1 += amt
        self.sumsq1 += a2

        self.q7.append((t, amt))
        self.n7 += 1
        self.sum7 += amt
        self.sumsq7 += a2

        if avail_at is not None and y is not None:
            if self.use_heap:
                heapq.heappush(self.pending_labels, (avail_at, t, y))
            else:
                self.pending_labels.append((avail_at, t, y))


def replay_causal_features(
    df: pd.DataFrame,
    hash_secret: str,
    *,
    return_entity_keys: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, list[str | None]]]:
    """O(N) strictly causal point-in-time feature replay over a DataFrame sorted by (TransactionDT, TransactionID).

    Performance target: 590,540 rows in < 30-60 seconds using deque windows and pre-allocated numpy arrays.
    """
    n = len(df)
    if n == 0:
        empty = pd.DataFrame(columns=list(FEATURE_COLUMNS), dtype=np.float64)
        if return_entity_keys:
            return empty, {et: [] for et in ENTITY_TYPES}
        return empty

    ts_arr = df["TransactionDT"].to_numpy(dtype=np.int64, copy=False)
    amt_arr = df["TransactionAmt"].to_numpy(dtype=np.float64, copy=False)

    # Verify non-decreasing TransactionDT
    if n > 1 and np.any(ts_arr[1:] < ts_arr[:-1]):
        raise ValueError("Input DataFrame must be sorted by (TransactionDT, TransactionID)")

    has_labels = "isFraud" in df.columns
    if has_labels:
        y_arr = df["isFraud"].to_numpy(dtype=np.int64, copy=False)
        if "available_at" in df.columns:
            avail_arr = df["available_at"].to_numpy(dtype=np.int64, copy=False)
        else:
            avail_arr = ts_arr + WINDOW_7D_SECONDS
        use_heap = bool(n > 1 and np.any(avail_arr[1:] < avail_arr[:-1]))
    else:
        y_arr = None
        avail_arr = None
        use_heap = False

    hasher = EntityHasher(hash_secret)
    entity_keys: dict[str, list[str | None]] = {}
    for et in ENTITY_TYPES:
        raw_col = ENTITY_RAW_COLUMNS[et]
        entity_keys[et] = hasher.hash_series(et, df[raw_col].tolist())

    # Pre-allocate output arrays (float64 matrix: N x 45)
    n_features = len(FEATURE_COLUMNS)
    out = np.zeros((n, n_features), dtype=np.float64)

    # Vectorized base transaction features (columns 0..4)
    out[:, 0] = amt_arr
    out[:, 1] = np.log1p(amt_arr)
    out[:, 2] = amt_arr - np.floor(amt_arr)
    tod_angle = (ts_arr % 86_400) * _TWO_PI_OVER_DAY
    out[:, 3] = np.sin(tod_angle)
    out[:, 4] = np.cos(tod_angle)

    # Replay each entity type independently (better CPU cache locality and cleaner loops!)
    ts_list = ts_arr.tolist()
    amt_list = amt_arr.tolist()
    y_list = y_arr.tolist() if y_arr is not None else None
    avail_list = avail_arr.tolist() if avail_arr is not None else None

    # Precompute same-second group boundaries [(start, end), ...]
    groups: list[tuple[int, int, int]] = []
    i = 0
    while i < n:
        t_cur = ts_list[i]
        j = i + 1
        while j < n and ts_list[j] == t_cur:
            j += 1
        groups.append((i, j, t_cur))
        i = j

    for et_idx, et in enumerate(ENTITY_TYPES):
        col_base = len(BASE_FEATURE_COLUMNS) + et_idx * len(PER_ENTITY_SUFFIXES)
        keys = entity_keys[et]

        c_missing = out[:, col_base + 0]
        c_n1 = out[:, col_base + 1]
        c_sum1 = out[:, col_base + 2]
        c_n7 = out[:, col_base + 3]
        c_sum7 = out[:, col_base + 4]
        c_mean7 = out[:, col_base + 5]
        c_z7 = out[:, col_base + 6]
        c_z7_valid = out[:, col_base + 7]
        c_mature_n = out[:, col_base + 8]
        c_mature_rate = out[:, col_base + 9]

        # Initialize default prior for mature_rate
        c_mature_rate.fill(MATURE_PRIOR_RATE)

        states: dict[str, _EntityReplayBucket] = {}

        for start, end, t_cur in groups:
            # Phase 1: READ strictly past-only snapshot for all events at second t_cur
            for idx in range(start, end):
                key = keys[idx]
                if key is None:
                    c_missing[idx] = 1.0
                    continue
                bucket = states.get(key)
                if bucket is None:
                    continue
                bucket.advance_to(t_cur)
                n7 = bucket.n7
                c_n1[idx] = bucket.n1
                c_sum1[idx] = bucket.sum1
                c_n7[idx] = n7
                c_sum7[idx] = bucket.sum7
                if n7 > 0:
                    z7, z7_valid, mean7 = compute_z7(
                        amt_list[idx], n7, bucket.sum7, bucket.sumsq7, bucket.q7
                    )
                    c_mean7[idx] = mean7
                    c_z7[idx] = z7
                    c_z7_valid[idx] = float(z7_valid)
                mn = bucket.mature_n
                c_mature_n[idx] = mn
                if mn > 0:
                    c_mature_rate[idx] = (bucket.mature_bad + MATURE_PRIOR_BAD) / (
                        mn + MATURE_PRIOR_ALPHA
                    )

            # Phase 2: BATCH WRITE all events at second t_cur
            for idx in range(start, end):
                key = keys[idx]
                if key is None:
                    continue
                bucket = states.get(key)
                if bucket is None:
                    bucket = _EntityReplayBucket(use_heap=use_heap)
                    states[key] = bucket
                bucket.add_event(
                    t_cur,
                    amt_list[idx],
                    avail_list[idx] if avail_list is not None else None,
                    y_list[idx] if y_list is not None else None,
                )

    feat_df = pd.DataFrame(out, columns=list(FEATURE_COLUMNS), index=df.index)
    if return_entity_keys:
        return feat_df, entity_keys
    return feat_df


@dataclass
class EntityProfileState:
    """Point-in-time profile snapshot for one entity before scoring a transaction at t."""

    missing: bool = True
    n1: int = 0
    sum1: float = 0.0
    n7: int = 0
    sum7: float = 0.0
    sumsq7: float = 0.0
    mature_n: int = 0
    mature_bad: int = 0
    events_7d: list[tuple[int, float]] = field(default_factory=list)


class OnlineFeatureComputer:
    """Computes the exact 45-feature vector for online scoring from point-in-time entity profiles."""

    @staticmethod
    def build_feature_dict(
        transaction_dt: int,
        transaction_amt: float,
        profiles: dict[str, EntityProfileState],
    ) -> dict[str, float]:
        tod_angle = (transaction_dt % 86_400) * _TWO_PI_OVER_DAY
        feats: dict[str, float] = {
            "transaction_amt": float(transaction_amt),
            "log1p_amt": math.log1p(transaction_amt),
            "amt_decimal": float(transaction_amt - math.floor(transaction_amt)),
            "hour_sin": math.sin(tod_angle),
            "hour_cos": math.cos(tod_angle),
        }

        for et in ENTITY_TYPES:
            p = profiles.get(et)
            if p is None or p.missing:
                feats[f"{et}_missing"] = 1.0
                feats[f"{et}_n1"] = 0.0
                feats[f"{et}_sum1"] = 0.0
                feats[f"{et}_n7"] = 0.0
                feats[f"{et}_sum7"] = 0.0
                feats[f"{et}_mean7"] = 0.0
                feats[f"{et}_z7"] = 0.0
                feats[f"{et}_z7_valid"] = 0.0
                feats[f"{et}_mature_n"] = 0.0
                feats[f"{et}_mature_rate"] = MATURE_PRIOR_RATE
            else:
                z7, z7_valid, mean7 = compute_z7(
                    transaction_amt,
                    p.n7,
                    p.sum7,
                    p.sumsq7,
                    p.events_7d if p.events_7d else None,
                )
                rate = (p.mature_bad + MATURE_PRIOR_BAD) / (p.mature_n + MATURE_PRIOR_ALPHA)
                feats[f"{et}_missing"] = 0.0
                feats[f"{et}_n1"] = float(p.n1)
                feats[f"{et}_sum1"] = float(p.sum1)
                feats[f"{et}_n7"] = float(p.n7)
                feats[f"{et}_sum7"] = float(p.sum7)
                feats[f"{et}_mean7"] = float(mean7)
                feats[f"{et}_z7"] = float(z7)
                feats[f"{et}_z7_valid"] = float(z7_valid)
                feats[f"{et}_mature_n"] = float(p.mature_n)
                feats[f"{et}_mature_rate"] = float(rate)

        return feats

    @classmethod
    def build_feature_vector(
        cls,
        transaction_dt: int,
        transaction_amt: float,
        profiles: dict[str, EntityProfileState],
    ) -> tuple[np.ndarray, dict[str, float]]:
        feats = cls.build_feature_dict(transaction_dt, transaction_amt, profiles)
        vec = np.array([feats[col] for col in FEATURE_COLUMNS], dtype=np.float64)
        return vec, feats

    @staticmethod
    def build_sanitized_feature_snapshot(
        transaction_dt: int,
        transaction_amt: float,
        feats: dict[str, float],
    ) -> dict[str, Any]:
        """Build whitelisted, non-PII entity feature snapshot for evidence tools and audit storage."""
        snap: dict[str, Any] = {
            "transaction_amt": round(float(transaction_amt), 2),
            "feature_asof": int(transaction_dt),
        }
        for et in ENTITY_TYPES:
            snap[et] = {
                "missing": bool(feats[f"{et}_missing"] >= 0.5),
                "n1": int(feats[f"{et}_n1"]),
                "sum1": round(float(feats[f"{et}_sum1"]), 2),
                "n7": int(feats[f"{et}_n7"]),
                "sum7": round(float(feats[f"{et}_sum7"]), 2),
                "z7": round(float(feats[f"{et}_z7"]), 4),
                "z7_valid": bool(feats[f"{et}_z7_valid"] >= 0.5),
                "mature_n": int(feats[f"{et}_mature_n"]),
                "mature_rate": round(float(feats[f"{et}_mature_rate"]), 6),
            }
        return snap
