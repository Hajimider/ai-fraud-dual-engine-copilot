"""Positive-slope Platt probability calibration and binary evaluation metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    arr = np.asarray(x, dtype=np.float64)
    clipped = np.clip(arr, -40.0, 40.0)
    res = 1.0 / (1.0 + np.exp(-clipped))
    if np.ndim(x) == 0:
        return float(res)
    return res


@dataclass
class PositivePlattCalibrator:
    """Fits p = sigmoid(a * raw_margin + b) with strictly positive slope a = exp(log_a) > 0."""

    slope: float = 1.0
    intercept: float = 0.0
    fit_samples: int = 0
    fit_positives: int = 0

    def fit(self, raw_margins: np.ndarray, y_true: np.ndarray) -> PositivePlattCalibrator:
        m = np.asarray(raw_margins, dtype=np.float64)
        y = np.asarray(y_true, dtype=np.float64)
        if m.ndim != 1 or len(m) != len(y):
            raise ValueError("raw_margins and y_true must be 1D arrays of identical length")
        if len(m) == 0:
            raise ValueError("Cannot fit Platt calibrator on empty calibration set")

        self.fit_samples = int(len(m))
        self.fit_positives = int(np.sum(y > 0.5))

        # Edge case: single-class calibration slice -> keep slope=1.0 and fit prior intercept
        if self.fit_positives == 0 or self.fit_positives == self.fit_samples:
            prior = np.clip((self.fit_positives + 0.5) / (self.fit_samples + 1.0), 1e-6, 1.0 - 1e-6)
            self.slope = 1.0
            self.intercept = float(math.log(prior / (1.0 - prior)) - float(np.mean(m)))
            return self

        def _nll_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            log_a = float(np.clip(params[0], -10.0, 5.0))
            b = float(params[1])
            a = math.exp(log_a)
            z = np.clip(a * m + b, -40.0, 40.0)
            # Stable log(1 + exp(z)) - y*z + tiny L2 regularization
            loss = float(np.mean(np.logaddexp(0.0, z) - y * z) + 1e-5 * (log_a * log_a + b * b))
            p = 1.0 / (1.0 + np.exp(-z))
            diff = p - y
            grad_log_a = float(np.mean(diff * (a * m)) + 2e-5 * log_a)
            grad_b = float(np.mean(diff) + 2e-5 * b)
            return loss, np.array([grad_log_a, grad_b], dtype=np.float64)

        res = minimize(
            _nll_and_grad,
            x0=np.array([0.0, 0.0], dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            bounds=[(-8.0, 4.0), (-20.0, 20.0)],
        )
        self.slope = float(math.exp(float(res.x[0])))
        self.intercept = float(res.x[1])
        return self

    def predict_proba(self, raw_margins: np.ndarray | float) -> np.ndarray | float:
        arr = np.asarray(raw_margins, dtype=np.float64)
        z = self.slope * arr + self.intercept
        out = sigmoid(z)
        if np.ndim(raw_margins) == 0:
            return float(np.clip(float(out), 0.0, 1.0))
        return np.clip(np.asarray(out, dtype=np.float64), 0.0, 1.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "slope": self.slope,
            "intercept": self.intercept,
            "fit_samples": self.fit_samples,
            "fit_positives": self.fit_positives,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PositivePlattCalibrator:
        return cls(
            slope=float(data["slope"]),
            intercept=float(data["intercept"]),
            fit_samples=int(data.get("fit_samples", 0)),
            fit_positives=int(data.get("fit_positives", 0)),
        )


def compute_equal_freq_calibration_table(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> list[dict[str, Any]]:
    """Compute equal-frequency (quantile) calibration table."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    n = len(y)
    if n == 0:
        return []

    order = np.argsort(p, kind="mergesort")
    y_sorted = y[order]
    p_sorted = p[order]
    actual_bins = min(n_bins, n)
    splits = np.array_split(np.arange(n), actual_bins)

    table: list[dict[str, Any]] = []
    for idx, sl in enumerate(splits):
        if len(sl) == 0:
            continue
        p_bin = p_sorted[sl]
        y_bin = y_sorted[sl]
        cnt = int(len(sl))
        mean_pred = float(np.mean(p_bin))
        actual_rate = float(np.mean(y_bin))
        table.append(
            {
                "bin": idx + 1,
                "count": cnt,
                "mean_pred": round(mean_pred, 6),
                "actual_rate": round(actual_rate, 6),
                "abs_error": round(abs(mean_pred - actual_rate), 6),
                "min_pred": round(float(p_bin[0]), 6),
                "max_pred": round(float(p_bin[-1]), 6),
            }
        )
    return table


def compute_binary_metrics(
    y_true: np.ndarray,
    raw_probs: np.ndarray,
    calibrated_probs: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute PR-AUC, ROC-AUC, raw/calibrated Brier scores, and equal-frequency calibration table."""
    y = np.asarray(y_true, dtype=np.int64)
    p_raw = np.clip(np.asarray(raw_probs, dtype=np.float64), 0.0, 1.0)
    p_cal = np.clip(np.asarray(calibrated_probs, dtype=np.float64), 0.0, 1.0)

    n = int(len(y))
    pos = int(np.sum(y == 1))
    has_both = 0 < pos < n

    pr_auc = float(average_precision_score(y, p_cal)) if has_both else None
    roc_auc = float(roc_auc_score(y, p_cal)) if has_both else None
    brier_raw = float(brier_score_loss(y, p_raw)) if n > 0 else None
    brier_cal = float(brier_score_loss(y, p_cal)) if n > 0 else None

    cal_table = compute_equal_freq_calibration_table(y, p_cal, n_bins=n_bins)
    ece = (
        float(sum(row["count"] * row["abs_error"] for row in cal_table) / n)
        if n > 0 and cal_table
        else None
    )

    return {
        "row_count": n,
        "positive_count": pos,
        "positive_rate": round(pos / n, 6) if n > 0 else None,
        "pr_auc": round(pr_auc, 6) if pr_auc is not None else None,
        "roc_auc": round(roc_auc, 6) if roc_auc is not None else None,
        "brier_raw": round(brier_raw, 6) if brier_raw is not None else None,
        "brier_calibrated": round(brier_cal, 6) if brier_cal is not None else None,
        "ece": round(ece, 6) if ece is not None else None,
        "calibration_table": cal_table,
    }
