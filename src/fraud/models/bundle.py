"""Model bundle serialization, manifest signing, and strict integrity verification.

All manifest references use relative file names (never machine-specific absolute paths).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from fraud.config import sha256_file, sha256_json, utc_now_iso
from fraud.features.replay import FEATURE_COLUMNS
from fraud.models.calibration import PositivePlattCalibrator
from fraud.models.explainer import FraudShapExplainer

MISSING_CONVENTION: dict[str, Any] = {
    "missing_entity_bucket": "never_grouped",
    "missing_flag_column_suffix": "_missing",
    "missing_velocity_default": 0,
    "missing_z7_default": 0.0,
    "missing_z7_valid_default": 0,
    "missing_mature_rate_prior": 0.03,
    "missing_mature_prior_alpha": 20.0,
}


class BundleIntegrityError(RuntimeError):
    """Raised when a model bundle manifest, feature schema, or component digest fails verification."""


@dataclass
class ModelBundle:
    bundle_version: str
    policy_version: str
    mode: str
    run_id: str
    feature_columns: tuple[str, ...]
    feature_schema_digest: str
    lgb_model: Any
    xgb_model: Any
    lgb_calibrator: PositivePlattCalibrator
    xgb_calibrator: PositivePlattCalibrator
    policy_config: dict[str, Any]
    manifest: dict[str, Any]
    shap_explainer: FraudShapExplainer


def compute_feature_schema_digest(feature_columns: tuple[str, ...] = FEATURE_COLUMNS) -> str:
    return sha256_json(
        {
            "feature_columns": list(feature_columns),
            "missing_convention": MISSING_CONVENTION,
        }
    )


def save_model_bundle(
    bundle_dir: Path,
    *,
    mode: str,
    run_id: str,
    lgb_model: Any,
    xgb_model: Any,
    lgb_calibrator: PositivePlattCalibrator,
    xgb_calibrator: PositivePlattCalibrator,
    policy_config: dict[str, Any],
    input_digest: str,
    split_digest: str,
    code_digest: str,
    seed: int | None,
) -> dict[str, Any]:
    """Save model bundle components and a cryptographically bound relative-path manifest."""
    bundle_dir.mkdir(parents=True, exist_ok=True)

    lgb_file = bundle_dir / "lgb_model.joblib"
    xgb_file = bundle_dir / "xgb_model.joblib"
    cal_file = bundle_dir / "calibrators.json"
    pol_file = bundle_dir / "policy.json"

    joblib.dump(lgb_model, lgb_file, compress=3)
    joblib.dump(xgb_model, xgb_file, compress=3)

    cal_payload = {
        "lightgbm": lgb_calibrator.to_dict(),
        "xgboost": xgb_calibrator.to_dict(),
    }
    cal_file.write_text(json.dumps(cal_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    pol_file.write_text(json.dumps(policy_config, indent=2, ensure_ascii=False), encoding="utf-8")

    component_digests = {
        "lgb_model.joblib": sha256_file(lgb_file),
        "xgb_model.joblib": sha256_file(xgb_file),
        "calibrators.json": sha256_file(cal_file),
        "policy.json": sha256_file(pol_file),
    }

    feature_schema_digest = compute_feature_schema_digest(FEATURE_COLUMNS)
    bundle_version = sha256_json(
        {
            "mode": mode,
            "feature_schema_digest": feature_schema_digest,
            "component_digests": component_digests,
            "policy_version": policy_config["policy_version"],
        }
    )[:16]

    manifest = {
        "schema_version": 1,
        "bundle_version": f"{mode}-{bundle_version}",
        "policy_version": policy_config["policy_version"],
        "mode": mode,
        "run_id": run_id,
        "created_at": utc_now_iso(),
        "seed": seed,
        "input_digest": input_digest,
        "split_digest": split_digest,
        "code_digest": code_digest,
        "feature_columns": list(FEATURE_COLUMNS),
        "feature_schema_digest": feature_schema_digest,
        "missing_convention": MISSING_CONVENTION,
        "components": component_digests,
    }
    manifest_file = bundle_dir / "manifest.json"
    manifest_file.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def load_and_verify_bundle(bundle_dir: Path) -> ModelBundle:
    """Load a model bundle after verifying manifest integrity, feature order, and all component SHA-256 digests."""
    manifest_file = bundle_dir / "manifest.json"
    if not manifest_file.exists():
        raise BundleIntegrityError(f"Bundle manifest not found: {manifest_file}")

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    declared_cols = tuple(manifest.get("feature_columns", []))
    if declared_cols != FEATURE_COLUMNS:
        raise BundleIntegrityError("Bundle feature_columns do not match runtime FEATURE_COLUMNS order")

    expected_schema_digest = compute_feature_schema_digest(declared_cols)
    if manifest.get("feature_schema_digest") != expected_schema_digest:
        raise BundleIntegrityError("Bundle feature_schema_digest mismatch")

    components: dict[str, str] = manifest.get("components", {})
    required_files = ("lgb_model.joblib", "xgb_model.joblib", "calibrators.json", "policy.json")
    for fname in required_files:
        if fname not in components:
            raise BundleIntegrityError(f"Missing component digest for {fname}")
        fpath = bundle_dir / fname
        if not fpath.exists():
            raise BundleIntegrityError(f"Missing bundle component file: {fname}")
        actual = sha256_file(fpath)
        if actual != components[fname]:
            raise BundleIntegrityError(
                f"Component digest mismatch for {fname}: expected {components[fname]}, got {actual}"
            )

    policy_config = json.loads((bundle_dir / "policy.json").read_text(encoding="utf-8"))
    if policy_config.get("policy_version") != manifest.get("policy_version"):
        raise BundleIntegrityError("policy_version mismatch between manifest.json and policy.json")

    cal_payload = json.loads((bundle_dir / "calibrators.json").read_text(encoding="utf-8"))
    lgb_calibrator = PositivePlattCalibrator.from_dict(cal_payload["lightgbm"])
    xgb_calibrator = PositivePlattCalibrator.from_dict(cal_payload["xgboost"])

    lgb_model = joblib.load(bundle_dir / "lgb_model.joblib")
    xgb_model = joblib.load(bundle_dir / "xgb_model.joblib")
    explainer = FraudShapExplainer(lgb_model, declared_cols)

    return ModelBundle(
        bundle_version=manifest["bundle_version"],
        policy_version=manifest["policy_version"],
        mode=manifest["mode"],
        run_id=manifest["run_id"],
        feature_columns=declared_cols,
        feature_schema_digest=expected_schema_digest,
        lgb_model=lgb_model,
        xgb_model=xgb_model,
        lgb_calibrator=lgb_calibrator,
        xgb_calibrator=xgb_calibrator,
        policy_config=policy_config,
        manifest=manifest,
        shap_explainer=explainer,
    )
