"""Dual-model training (LightGBM primary + XGBoost challenger) with strict temporal validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score

from fraud.features.replay import FEATURE_COLUMNS
from fraud.models.calibration import (
    PositivePlattCalibrator,
    compute_binary_metrics,
    sigmoid,
)
from fraud.models.explainer import FraudShapExplainer


@dataclass
class TrainingArtifacts:
    lgb_model: lgb.LGBMClassifier
    xgb_model: xgb.XGBClassifier
    lgb_calibrator: PositivePlattCalibrator
    xgb_calibrator: PositivePlattCalibrator
    lgb_val_pr_auc: float
    xgb_val_pr_auc: float
    lgb_best_params: dict[str, Any]
    xgb_best_params: dict[str, Any]
    calibration_metrics: dict[str, Any]
    global_shap_importance: list[dict[str, Any]]
    lgb_raw_margins: np.ndarray
    lgb_calibrated_pd: np.ndarray
    xgb_raw_margins: np.ndarray
    xgb_calibrated_pd: np.ndarray


def predict_lgb_raw_margin(model: lgb.LGBMClassifier, X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[0] == 1 and hasattr(model, "booster_"):
        return np.asarray(model.booster_.predict(arr, raw_score=True, num_threads=1), dtype=np.float64)
    return np.asarray(model.predict(arr, raw_score=True), dtype=np.float64)


def predict_xgb_raw_margin(model: xgb.XGBClassifier, X: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict(X, output_margin=True), dtype=np.float64)


def train_dual_models(
    X_all: np.ndarray,
    y_all: np.ndarray,
    masks: dict[str, np.ndarray],
    *,
    seed: int = 2026,
    mode: str = "demo",
) -> TrainingArtifacts:
    """Train LightGBM (primary) and XGBoost (challenger) on identical visible features and temporal splits.

    1. Select hyperparameters via Block 0-2 fit -> Block 3 validation optimizing PR-AUC.
    2. Refit final models on Block 0-3 (available_at < Block 4 start).
    3. Fit independent positive-slope Platt calibrators on Block 4 calibration slice (days 0..9).
    """
    X = np.asarray(X_all, dtype=np.float64)
    y = np.asarray(y_all, dtype=np.int64)

    fit_m = masks["fit"]
    val_m = masks["val"]
    train_full_m = masks["train_full"]
    calib_m = masks["calib"]

    X_fit, y_fit = X[fit_m], y[fit_m]
    X_val, y_val = X[val_m], y[val_m]
    X_train_full, y_train_full = X[train_full_m], y[train_full_m]
    X_calib, y_calib = X[calib_m], y[calib_m]

    pos_cnt = max(1, int(np.sum(y_fit == 1)))
    neg_cnt = max(1, int(np.sum(y_fit == 0)))
    scale_pos = min(15.0, max(1.0, float(neg_cnt / pos_cnt) ** 0.5))

    is_full = mode == "full"
    max_estimators = 450 if is_full else 250
    lgb_candidates = [
        {"num_leaves": 31, "learning_rate": 0.05, "min_child_samples": 40, "subsample": 0.8, "colsample_bytree": 0.8},
        {"num_leaves": 63, "learning_rate": 0.04, "min_child_samples": 60, "subsample": 0.8, "colsample_bytree": 0.75},
    ]

    best_lgb_ap = -1.0
    best_lgb_cfg: dict[str, Any] = {}
    best_lgb_iters = 100

    for cfg in lgb_candidates:
        model = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=max_estimators,
            random_state=seed,
            n_jobs=-1,
            verbosity=-1,
            scale_pos_weight=scale_pos,
            subsample_freq=1,
            **cfg,
        )
        model.fit(
            X_fit,
            y_fit,
            eval_set=[(X_val, y_val)],
            eval_metric="average_precision",
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
        )
        val_margin = predict_lgb_raw_margin(model, X_val)
        ap = float(average_precision_score(y_val, sigmoid(val_margin)))
        if ap > best_lgb_ap:
            best_lgb_ap = ap
            best_lgb_cfg = dict(cfg)
            best_lgb_iters = max(40, int(model.best_iteration_ or 100))

    lgb_final = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=int(round(best_lgb_iters * 1.1)),
        random_state=seed,
        n_jobs=-1,
        verbosity=-1,
        scale_pos_weight=scale_pos,
        subsample_freq=1,
        **best_lgb_cfg,
    )
    lgb_final.fit(X_train_full, y_train_full)

    # XGBoost challenger on identical features, labels, and splits
    xgb_candidates = [
        {"max_depth": 5, "learning_rate": 0.05, "min_child_weight": 10, "subsample": 0.8, "colsample_bytree": 0.8},
        {"max_depth": 7, "learning_rate": 0.04, "min_child_weight": 20, "subsample": 0.8, "colsample_bytree": 0.75},
    ]
    best_xgb_ap = -1.0
    best_xgb_cfg: dict[str, Any] = {}
    best_xgb_iters = 100

    for cfg in xgb_candidates:
        model = xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="aucpr",
            tree_method="hist",
            n_estimators=max_estimators,
            random_state=seed,
            n_jobs=-1,
            scale_pos_weight=scale_pos,
            early_stopping_rounds=30,
            **cfg,
        )
        model.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
        val_margin = predict_xgb_raw_margin(model, X_val)
        ap = float(average_precision_score(y_val, sigmoid(val_margin)))
        if ap > best_xgb_ap:
            best_xgb_ap = ap
            best_xgb_cfg = dict(cfg)
            best_xgb_iters = max(40, int((model.best_iteration or 99) + 1))

    xgb_final = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        n_estimators=int(round(best_xgb_iters * 1.1)),
        random_state=seed,
        n_jobs=-1,
        scale_pos_weight=scale_pos,
        **best_xgb_cfg,
    )
    xgb_final.fit(X_train_full, y_train_full, verbose=False)

    # Positive-slope Platt calibration on Block 4 calibration slice (days 0..9)
    lgb_calib_margin = predict_lgb_raw_margin(lgb_final, X_calib)
    xgb_calib_margin = predict_xgb_raw_margin(xgb_final, X_calib)

    lgb_calibrator = PositivePlattCalibrator().fit(lgb_calib_margin, y_calib)
    xgb_calibrator = PositivePlattCalibrator().fit(xgb_calib_margin, y_calib)

    # Predict across full dataset for downstream policy selection (Block 4 policy) & blind evaluation (Block 5-6)
    lgb_all_margin = predict_lgb_raw_margin(lgb_final, X)
    xgb_all_margin = predict_xgb_raw_margin(xgb_final, X)
    lgb_all_cal = np.asarray(lgb_calibrator.predict_proba(lgb_all_margin), dtype=np.float64)
    xgb_all_cal = np.asarray(xgb_calibrator.predict_proba(xgb_all_margin), dtype=np.float64)

    calibration_metrics = {
        "lightgbm": compute_binary_metrics(
            y_calib,
            np.asarray(sigmoid(lgb_calib_margin), dtype=np.float64),
            np.asarray(lgb_calibrator.predict_proba(lgb_calib_margin), dtype=np.float64),
        ),
        "xgboost": compute_binary_metrics(
            y_calib,
            np.asarray(sigmoid(xgb_calib_margin), dtype=np.float64),
            np.asarray(xgb_calibrator.predict_proba(xgb_calib_margin), dtype=np.float64),
        ),
    }

    explainer = FraudShapExplainer(lgb_final, FEATURE_COLUMNS)
    global_shap = explainer.compute_global_importance(X_calib, max_samples=1500, seed=seed)

    return TrainingArtifacts(
        lgb_model=lgb_final,
        xgb_model=xgb_final,
        lgb_calibrator=lgb_calibrator,
        xgb_calibrator=xgb_calibrator,
        lgb_val_pr_auc=round(best_lgb_ap, 6),
        xgb_val_pr_auc=round(best_xgb_ap, 6),
        lgb_best_params={**best_lgb_cfg, "n_estimators": int(round(best_lgb_iters * 1.1))},
        xgb_best_params={**best_xgb_cfg, "n_estimators": int(round(best_xgb_iters * 1.1))},
        calibration_metrics=calibration_metrics,
        global_shap_importance=global_shap,
        lgb_raw_margins=lgb_all_margin,
        lgb_calibrated_pd=lgb_all_cal,
        xgb_raw_margins=xgb_all_margin,
        xgb_calibrated_pd=xgb_all_cal,
    )
