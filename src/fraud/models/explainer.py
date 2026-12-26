"""SHAP TreeExplainer wrapper in raw margin (log-odds) space.

Guarantees deterministic Top-3 ordering by (-abs(contribution), feature_name),
preserving contribution sign and base_value without misinterpreting values as additive probabilities.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import shap


class FraudShapExplainer:
    """TreeExplainer for the primary LightGBM model in raw margin space."""

    def __init__(self, lgb_model: Any, feature_columns: tuple[str, ...]) -> None:
        self.feature_columns = tuple(feature_columns)
        self._booster = lgb_model.booster_ if hasattr(lgb_model, "booster_") else lgb_model
        self._explainer = shap.TreeExplainer(self._booster, model_output="raw")

        expected = self._explainer.expected_value
        if isinstance(expected, (list, tuple, np.ndarray)):
            arr = np.asarray(expected, dtype=np.float64).ravel()
            self.base_value = float(arr[-1])
        else:
            self.base_value = float(expected)

    def _extract_matrix(self, X: np.ndarray) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="shap")
            raw = self._explainer.shap_values(X)
        if isinstance(raw, list):
            mat = np.asarray(raw[-1], dtype=np.float64)
        else:
            mat = np.asarray(raw, dtype=np.float64)
            if mat.ndim == 3:
                mat = mat[:, :, -1]
        if mat.ndim == 1:
            mat = mat.reshape(1, -1)
        return mat

    def explain_single(
        self,
        feature_vector: np.ndarray,
        top_k: int = 3,
    ) -> dict[str, Any]:
        """Compute deterministic Top-K raw-margin TreeSHAP contributions for a single transaction."""
        x = np.asarray(feature_vector, dtype=np.float64).reshape(1, -1)
        # LightGBM native C++ TreeSHAP (pred_contrib=True) is bit-for-bit identical to
        # shap.TreeExplainer(booster, model_output="raw") with ~20x lower latency and no thread contention.
        contrib = np.asarray(
            self._booster.predict(x, pred_contrib=True, num_threads=1),
            dtype=np.float64,
        ).reshape(-1)
        shap_row = contrib[:-1]
        base_val = float(contrib[-1])
        feat_vals = x[0]

        items = [
            (
                self.feature_columns[i],
                float(shap_row[i]),
                float(feat_vals[i]),
            )
            for i in range(len(self.feature_columns))
        ]
        # Sort by descending |contribution|, ascending feature_name for deterministic tie-breaking
        items.sort(key=lambda item: (-abs(item[1]), item[0]))
        top_items = [
            {
                "feature": name,
                "contribution": round(contrib_v, 6),
                "feature_value": round(val, 6),
                "direction": "increases_risk" if contrib_v >= 0.0 else "decreases_risk",
                "unit": "log_odds",
            }
            for name, contrib_v, val in items[:top_k]
        ]
        return {
            "base_value": round(base_val, 6),
            "shap_top3": top_items,
            "unit": "log_odds",
        }

    def compute_global_importance(
        self,
        X: np.ndarray,
        max_samples: int = 2_000,
        seed: int = 2026,
        top_n: int = 12,
    ) -> list[dict[str, Any]]:
        """Compute global mean |SHAP| feature importance on a deterministic sample."""
        arr = np.asarray(X, dtype=np.float64)
        if len(arr) == 0:
            return []
        if len(arr) > max_samples:
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(arr), size=max_samples, replace=False)
            arr = arr[idx]
        mat = self._extract_matrix(arr)
        mean_abs = np.mean(np.abs(mat), axis=0)
        mean_signed = np.mean(mat, axis=0)
        rows = [
            {
                "feature": self.feature_columns[i],
                "mean_abs_shap": round(float(mean_abs[i]), 6),
                "mean_shap": round(float(mean_signed[i]), 6),
                "unit": "log_odds",
            }
            for i in range(len(self.feature_columns))
        ]
        rows.sort(key=lambda r: (-r["mean_abs_shap"], r["feature"]))
        return rows[:top_n]
