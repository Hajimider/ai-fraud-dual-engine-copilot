"""LightGBM primary model, XGBoost challenger, Platt calibration, SHAP explanations, and model bundles."""

from fraud.models.bundle import (
    BundleIntegrityError,
    ModelBundle,
    load_and_verify_bundle,
    save_model_bundle,
)
from fraud.models.calibration import (
    PositivePlattCalibrator,
    compute_binary_metrics,
    compute_equal_freq_calibration_table,
    sigmoid,
)
from fraud.models.explainer import FraudShapExplainer
from fraud.models.trainer import TrainingArtifacts, train_dual_models

__all__ = [
    "BundleIntegrityError",
    "FraudShapExplainer",
    "ModelBundle",
    "PositivePlattCalibrator",
    "TrainingArtifacts",
    "compute_binary_metrics",
    "compute_equal_freq_calibration_table",
    "load_and_verify_bundle",
    "save_model_bundle",
    "sigmoid",
    "train_dual_models",
]
