"""VisionInspect AI - PatchCore Statistical Threshold Calibration Module.

Provides leakage-safe, category-isolated threshold calibration using exclusively
nominal validation data from Protocol A.
- Calculates empirical quantile thresholds corresponding to nominal false-positive targets.
- Documents finite-sample statistical boundaries and resolution limits.
- Evaluates operational inspection decisions while decoupling statistical anomaly flags
  from industrial quality acceptance.
- Rejects unapproved categories, non-finite scores, and test-set contamination.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .feature_extractor import PatchCoreError
from .model import APPROVED_CATEGORIES, PatchCoreModel

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Custom Exceptions
# ---------------------------------------------------------------------------

class CalibrationError(PatchCoreError):
    """Base exception for threshold calibration errors."""


class InvalidCalibrationDataError(CalibrationError):
    """Raised when calibration data violates normality, category, or integrity constraints."""


class InvalidThresholdError(CalibrationError):
    """Raised when thresholds or targets fail validity checks."""


# ---------------------------------------------------------------------------
# Configuration and Data Containers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CalibrationConfig:
    """Configuration parameters for threshold calibration.

    Attributes:
        nominal_fpr_target: Target nominal false-positive rate (alpha), e.g. 0.01 for 1%.
        quantile_method: NumPy quantile estimation method (default: 'linear').
        version: Semantic schema version.
    """

    nominal_fpr_target: float = 0.01
    quantile_method: str = "linear"
    version: str = "1.0.0"

    def __post_init__(self) -> None:
        """Validates configuration bounds."""
        if (
            isinstance(self.nominal_fpr_target, bool)
            or not isinstance(self.nominal_fpr_target, (int, float))
            or not math.isfinite(float(self.nominal_fpr_target))
            or not (0.0 < float(self.nominal_fpr_target) < 1.0)
        ):
            raise InvalidThresholdError(
                f"nominal_fpr_target must be finite and strictly between 0.0 and 1.0, got {self.nominal_fpr_target}"
            )
        valid_methods = (
            "linear",
            "lower",
            "higher",
            "midpoint",
            "nearest",
            "weibull",
        )
        if self.quantile_method not in valid_methods:
            raise InvalidThresholdError(
                f"quantile_method '{self.quantile_method}' not supported. Expected one of {valid_methods}"
            )


def _validate_finite_number(value: Any, field_name: str, context: str = "") -> float:
    """Validates that a value is a finite real number (rejecting bool, NaN, Inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidThresholdError(
            f"{field_name}{' for ' + context if context else ''} must be a numeric float, got {value!r}"
        )
    fval = float(value)
    if not math.isfinite(fval):
        raise InvalidThresholdError(
            f"{field_name}{' for ' + context if context else ''} must be finite (rejected non-finite value {fval})"
        )
    return fval


@dataclass(frozen=True)
class CategoryThreshold:
    """Statistical calibration metadata and threshold for a single category."""

    category: str
    threshold: float
    nominal_fpr_target: float
    quantile_method: str
    num_calibration_samples: int
    score_min: float
    score_max: float
    score_mean: float
    score_std: float
    validation_exceedance_rate: float
    calibrated_at_utc: str
    model_artifact_sha256: Optional[str] = None
    statistical_limitations: str = field(
        default=(
            "Calibrated exclusively on nominal validation data. "
            "Does not establish defect sensitivity (recall) or guarantee production FPR "
            "due to finite-sample sampling variance."
        )
    )

    def __post_init__(self) -> None:
        """Validates category, finite threshold, and calibration statistics."""
        if not isinstance(self.category, str) or self.category.strip().lower() not in APPROVED_CATEGORIES:
            raise InvalidCalibrationDataError(
                f"Category '{self.category}' is not in approved categories {APPROVED_CATEGORIES}"
            )
        _validate_finite_number(self.threshold, "threshold", self.category)
        fpr = _validate_finite_number(self.nominal_fpr_target, "nominal_fpr_target", self.category)
        if not (0.0 < fpr < 1.0):
            raise InvalidThresholdError(
                f"nominal_fpr_target for '{self.category}' must be in (0.0, 1.0), got {fpr}"
            )
        if isinstance(self.num_calibration_samples, bool) or not isinstance(self.num_calibration_samples, int) or self.num_calibration_samples < 1:
            raise InvalidCalibrationDataError(
                f"num_calibration_samples for '{self.category}' must be a positive integer, got {self.num_calibration_samples!r}"
            )
        _validate_finite_number(self.score_min, "score_min", self.category)
        _validate_finite_number(self.score_max, "score_max", self.category)
        _validate_finite_number(self.score_mean, "score_mean", self.category)
        _validate_finite_number(self.score_std, "score_std", self.category)
        _validate_finite_number(self.validation_exceedance_rate, "validation_exceedance_rate", self.category)

    def to_dict(self) -> Dict[str, Any]:
        """Converts threshold dataclass to dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class InspectionDecision:
    """Operational inspection outcome for an anomaly detection query.

    Attributes:
        category: Inspected product category.
        anomaly_score: Continuous query anomaly score.
        threshold: Category-specific operational threshold.
        is_anomaly: True if anomaly_score > threshold.
        confidence_margin: Signed distance from decision boundary (score - threshold).
        decision_policy: Name of the decision policy rule.
        caveat: Explicit disclaimer distinguishing statistical anomaly flags from industrial acceptance.
    """

    category: str
    anomaly_score: float
    threshold: float
    is_anomaly: bool
    confidence_margin: float
    decision_policy: str = "CALIBRATED_NOMINAL_QUANTILE"
    caveat: str = (
        "Statistical anomaly flag based on nominal distribution percentile. "
        "Does not constitute industrial quality acceptance adjudication."
    )

    def to_dict(self) -> Dict[str, Any]:
        """Converts decision to dictionary representation."""
        return asdict(self)


@dataclass
class CalibrationResult:
    """Consolidated calibration result covering all evaluated categories."""

    calibration_id: str
    calibrated_at_utc: str
    dataset_split: str
    protocol: str
    config: CalibrationConfig
    category_thresholds: Dict[str, CategoryThreshold] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Converts calibration result to dictionary representation."""
        return {
            "calibration_id": self.calibration_id,
            "calibrated_at_utc": self.calibrated_at_utc,
            "dataset_split": self.dataset_split,
            "protocol": self.protocol,
            "config": asdict(self.config),
            "category_thresholds": {
                k: v.to_dict() for k, v in self.category_thresholds.items()
            },
            "metadata": self.metadata,
        }

    def save_json(self, path: Union[str, Path]) -> Path:
        """Atomically saves calibration result to JSON."""
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        temp_path = target_path.with_suffix(target_path.suffix + ".tmp")
        try:
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f, indent=2)
            temp_path.replace(target_path)
        except Exception:
            if temp_path.exists():
                temp_path.unlink()
            raise

        logger.info("Saved calibration result to %s", target_path)
        return target_path

    @classmethod
    def load_json(
        cls,
        path: Union[str, Path],
        require_all_approved: bool = False,
    ) -> CalibrationResult:
        """Loads and validates calibration thresholds from JSON.

        Supports both the full calibration report schema (`category_thresholds` + `config`,
        e.g., `patchcore_calibration_report.json`) and the compact deployable thresholds schema
        (`categories` + top-level calibration fields, e.g., `calibrated_thresholds.json`).

        Args:
            path: Path to the calibration JSON artifact.
            require_all_approved: If True, requires all APPROVED_CATEGORIES to be present.

        Returns:
            Validated CalibrationResult instance.

        Raises:
            FileNotFoundError: If calibration file does not exist.
            InvalidCalibrationDataError: If schema, categories, or required metadata are missing/invalid.
            InvalidThresholdError: If any threshold or quantile target is invalid or non-finite.
        """
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Calibration file not found: {p}")

        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, dict):
            raise InvalidCalibrationDataError(
                f"Calibration artifact '{p}' must decode to a JSON object, got {type(data).__name__}"
            )

        # Validate required top-level calibration provenance metadata
        dataset_split = data.get("dataset_split")
        if not isinstance(dataset_split, str) or not dataset_split.strip():
            raise InvalidCalibrationDataError(
                f"Calibration artifact '{p}' is missing required non-empty 'dataset_split' metadata."
            )
        if dataset_split.strip().lower() == "test":
            raise InvalidCalibrationDataError(
                f"Protocol violation in '{p}': calibration dataset_split cannot be 'test'."
            )

        protocol = data.get("protocol")
        if not isinstance(protocol, str) or not protocol.strip():
            raise InvalidCalibrationDataError(
                f"Calibration artifact '{p}' is missing required non-empty 'protocol' metadata."
            )

        calibrated_at_utc = data.get("calibrated_at_utc")
        if not isinstance(calibrated_at_utc, str) or not calibrated_at_utc.strip():
            raise InvalidCalibrationDataError(
                f"Calibration artifact '{p}' is missing required non-empty 'calibrated_at_utc' metadata."
            )

        # Support both nested `config` (report schema) and top-level config fields (deployable schema)
        if "config" in data:
            cfg_dict = data["config"]
            if not isinstance(cfg_dict, dict):
                raise InvalidCalibrationDataError(
                    f"Calibration artifact '{p}' field 'config' must be a JSON object."
                )
        else:
            cfg_dict = data

        if "nominal_fpr_target" not in cfg_dict or "quantile_method" not in cfg_dict:
            raise InvalidCalibrationDataError(
                f"Calibration artifact '{p}' is missing required 'nominal_fpr_target' or 'quantile_method' configuration."
            )

        raw_fpr = _validate_finite_number(
            cfg_dict["nominal_fpr_target"], "nominal_fpr_target", str(p)
        )
        config = CalibrationConfig(
            nominal_fpr_target=raw_fpr,
            quantile_method=str(cfg_dict["quantile_method"]),
            version=str(cfg_dict.get("version", data.get("version", "1.0.0"))),
        )

        # Support both `category_thresholds` (report schema) and `categories` (deployable schema)
        if "category_thresholds" in data:
            raw_categories = data["category_thresholds"]
            source_key = "category_thresholds"
        elif "categories" in data:
            raw_categories = data["categories"]
            source_key = "categories"
        else:
            raise InvalidCalibrationDataError(
                f"Calibration artifact '{p}' is missing category threshold mapping "
                "('category_thresholds' or 'categories')."
            )

        if not isinstance(raw_categories, dict) or not raw_categories:
            raise InvalidCalibrationDataError(
                f"Calibration artifact '{p}' field '{source_key}' must be a non-empty object."
            )

        required_entry_fields = (
            "threshold",
            "num_calibration_samples",
            "score_min",
            "score_max",
            "score_mean",
            "score_std",
            "validation_exceedance_rate",
        )

        thresh_map: Dict[str, CategoryThreshold] = {}
        for cat, t_data in raw_categories.items():
            if not isinstance(cat, str) or cat.strip().lower() not in APPROVED_CATEGORIES:
                raise InvalidCalibrationDataError(
                    f"Calibration artifact '{p}' contains unapproved category '{cat}'. "
                    f"Approved categories: {APPROVED_CATEGORIES}"
                )
            norm_cat = cat.strip().lower()

            if not isinstance(t_data, dict):
                raise InvalidCalibrationDataError(
                    f"Calibration entry for '{norm_cat}' in '{p}' must be a JSON object."
                )

            if "category" in t_data:
                inner_cat = str(t_data["category"]).strip().lower()
                if inner_cat != norm_cat:
                    raise InvalidCalibrationDataError(
                        f"Category mismatch in '{p}': key '{norm_cat}' has inner category '{t_data['category']}'."
                    )

            missing_fields = [k for k in required_entry_fields if k not in t_data]
            if missing_fields:
                raise InvalidCalibrationDataError(
                    f"Calibration entry for '{norm_cat}' in '{p}' is missing required fields: {missing_fields}"
                )

            entry_threshold = _validate_finite_number(t_data["threshold"], "threshold", norm_cat)
            entry_fpr = _validate_finite_number(
                t_data.get("nominal_fpr_target", config.nominal_fpr_target),
                "nominal_fpr_target",
                norm_cat,
            )
            entry_method = str(t_data.get("quantile_method", config.quantile_method))
            if entry_method != config.quantile_method:
                raise InvalidCalibrationDataError(
                    f"Quantile method mismatch for '{norm_cat}' in '{p}': "
                    f"expected '{config.quantile_method}', got '{entry_method}'."
                )

            raw_n = t_data["num_calibration_samples"]
            if isinstance(raw_n, bool) or not isinstance(raw_n, int) or raw_n < 1:
                raise InvalidCalibrationDataError(
                    f"Invalid 'num_calibration_samples' for '{norm_cat}' in '{p}': {raw_n!r}"
                )

            sc_min = _validate_finite_number(t_data["score_min"], "score_min", norm_cat)
            sc_max = _validate_finite_number(t_data["score_max"], "score_max", norm_cat)
            sc_mean = _validate_finite_number(t_data["score_mean"], "score_mean", norm_cat)
            sc_std = _validate_finite_number(t_data["score_std"], "score_std", norm_cat)
            val_exc = _validate_finite_number(
                t_data["validation_exceedance_rate"],
                "validation_exceedance_rate",
                norm_cat,
            )

            entry_calib_at = str(t_data.get("calibrated_at_utc", calibrated_at_utc))
            limitations = t_data.get("statistical_limitations")
            if not limitations:
                emp_res = 1.0 / raw_n
                limitations = (
                    f"N={raw_n} normal samples yields empirical resolution 1/N = {emp_res:.4f} "
                    f"({emp_res * 100:.2f}%). Target nominal FPR {entry_fpr * 100:.2f}% "
                    f"lies {'below' if entry_fpr < emp_res else 'above'} discrete resolution."
                )

            sha_val = t_data.get("model_artifact_sha256")
            if sha_val is not None and not isinstance(sha_val, str):
                raise InvalidCalibrationDataError(
                    f"Invalid model_artifact_sha256 type for '{norm_cat}' in '{p}': {type(sha_val).__name__}"
                )

            thresh_map[norm_cat] = CategoryThreshold(
                category=norm_cat,
                threshold=entry_threshold,
                nominal_fpr_target=entry_fpr,
                quantile_method=entry_method,
                num_calibration_samples=raw_n,
                score_min=sc_min,
                score_max=sc_max,
                score_mean=sc_mean,
                score_std=sc_std,
                validation_exceedance_rate=val_exc,
                calibrated_at_utc=entry_calib_at,
                model_artifact_sha256=sha_val,
                statistical_limitations=str(limitations),
            )

        if require_all_approved:
            missing_cats = [c for c in APPROVED_CATEGORIES if c not in thresh_map]
            if missing_cats:
                raise InvalidCalibrationDataError(
                    f"Calibration artifact '{p}' is missing approved categories: {missing_cats}"
                )

        metadata = data.get("metadata")
        if metadata is None:
            metadata = {}
        elif not isinstance(metadata, dict):
            raise InvalidCalibrationDataError(
                f"Calibration artifact '{p}' field 'metadata' must be a JSON object if present."
            )
        else:
            metadata = dict(metadata)

        if "reference_comparison_5pct_thresholds" in data and "reference_comparison_5pct_thresholds" not in metadata:
            metadata["reference_comparison_5pct_thresholds"] = data["reference_comparison_5pct_thresholds"]

        return cls(
            calibration_id=str(data.get("calibration_id", "patchcore_calibration")),
            calibrated_at_utc=calibrated_at_utc,
            dataset_split=dataset_split,
            protocol=protocol,
            config=config,
            category_thresholds=thresh_map,
            metadata=metadata,
        )


# ---------------------------------------------------------------------------
# Threshold Calibrator Engine
# ---------------------------------------------------------------------------

class PatchCoreThresholdCalibrator:
    """Computes empirical quantile anomaly thresholds using nominal validation data."""

    def __init__(self, config: Optional[CalibrationConfig] = None) -> None:
        """Initializes the threshold calibrator."""
        self.config = config or CalibrationConfig()

    @staticmethod
    def _compute_sha256(path: Union[str, Path]) -> str:
        """Computes SHA-256 hash of a file."""
        p = Path(path)
        if not p.is_file():
            return ""
        hasher = hashlib.sha256()
        with open(p, "rb") as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
        return hasher.hexdigest()

    def compute_threshold_from_scores(
        self,
        category: str,
        scores: Sequence[float],
        model_artifact_sha256: Optional[str] = None,
    ) -> CategoryThreshold:
        """Calculates the empirical quantile threshold from a sequence of nominal scores.

        Args:
            category: Product category name.
            scores: Sequence of nominal image anomaly scores.
            model_artifact_sha256: Optional SHA-256 hash of model artifact.

        Returns:
            CategoryThreshold dataclass containing calibration statistics.

        Raises:
            InvalidCalibrationDataError: If scores are empty, non-finite, or category invalid.
        """
        if not isinstance(category, str) or category.strip().lower() not in APPROVED_CATEGORIES:
            raise InvalidCalibrationDataError(
                f"Category '{category}' is invalid. Approved categories: {APPROVED_CATEGORIES}"
            )
        norm_cat = category.strip().lower()

        if len(scores) == 0:
            raise InvalidCalibrationDataError(
                f"Cannot calibrate threshold for category '{norm_cat}' on empty scores sequence."
            )

        scores_arr = np.asarray(scores, dtype=np.float64)
        if np.isnan(scores_arr).any() or np.isinf(scores_arr).any():
            raise InvalidCalibrationDataError(
                f"Anomaly scores for category '{norm_cat}' contain non-finite (NaN or Inf) values."
            )

        n_samples = len(scores_arr)
        q = 1.0 - self.config.nominal_fpr_target

        # Empirical quantile calculation
        threshold_val = float(
            np.quantile(scores_arr, q, method=self.config.quantile_method)
        )

        # Observed empirical exceedance on calibration set
        exceed_count = int(np.sum(scores_arr > threshold_val))
        observed_exceedance = float(exceed_count / n_samples)

        sc_min = float(np.min(scores_arr))
        sc_max = float(np.max(scores_arr))
        sc_mean = float(np.mean(scores_arr))
        sc_std = float(np.std(scores_arr))

        # Resolution documentation
        empirical_resolution = 1.0 / n_samples
        resolution_warning = (
            f"N={n_samples} normal samples yields empirical resolution 1/N = {empirical_resolution:.4f} "
            f"({empirical_resolution * 100:.2f}%). Target nominal FPR {self.config.nominal_fpr_target * 100:.2f}% "
            f"lies {'below' if self.config.nominal_fpr_target < empirical_resolution else 'above'} discrete resolution."
        )

        return CategoryThreshold(
            category=norm_cat,
            threshold=threshold_val,
            nominal_fpr_target=self.config.nominal_fpr_target,
            quantile_method=self.config.quantile_method,
            num_calibration_samples=n_samples,
            score_min=sc_min,
            score_max=sc_max,
            score_mean=sc_mean,
            score_std=sc_std,
            validation_exceedance_rate=observed_exceedance,
            calibrated_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            model_artifact_sha256=model_artifact_sha256,
            statistical_limitations=resolution_warning,
        )

    def calibrate_from_validation(
        self,
        models: Dict[str, PatchCoreModel],
        val_manifest_path: Union[str, Path],
        dataset_root: Union[str, Path],
        model_artifact_paths: Optional[Dict[str, Union[str, Path]]] = None,
    ) -> CalibrationResult:
        """Calibrates category thresholds using exclusively Protocol A validation manifest.

        Args:
            models: Mapping of category to fitted PatchCoreModel.
            val_manifest_path: Path to val_manifest.json.
            dataset_root: Path to raw dataset root.
            model_artifact_paths: Optional mapping of category to saved model file.

        Returns:
            CalibrationResult dataclass.

        Raises:
            InvalidCalibrationDataError: If manifest contains anomalous images or test data.
        """
        p_manifest = Path(val_manifest_path)
        if not p_manifest.is_file():
            raise FileNotFoundError(f"Validation manifest not found: {p_manifest}")

        # Explicit check against test manifest paths to enforce zero leakage
        if "test" in p_manifest.name.lower():
            raise InvalidCalibrationDataError(
                f"Protocol violation: Attempted to calibrate using test manifest '{p_manifest.name}'! "
                "Calibration must use strictly validation split data."
            )

        with open(p_manifest, "r", encoding="utf-8") as f:
            data = json.load(f)

        records = data.get("records", [])
        if not records:
            raise InvalidCalibrationDataError(f"Validation manifest {p_manifest} contains zero records.")

        # STRICT LEAKAGE PREVENTION: Verify 100% normal samples
        anom_recs = [r for r in records if r.get("is_anomalous", False)]
        if anom_recs:
            raise InvalidCalibrationDataError(
                f"Protocol A validation data must be exclusively normal! Found {len(anom_recs)} anomalous records."
            )

        root = Path(dataset_root)
        from src.preprocessing.preprocessor import ImagePreprocessor
        preprocessor = ImagePreprocessor()

        # Group records by category
        records_by_cat: Dict[str, List[Dict[str, Any]]] = {}
        for r in records:
            cat = r.get("category", "")
            if cat in APPROVED_CATEGORIES:
                records_by_cat.setdefault(cat, []).append(r)

        category_thresholds: Dict[str, CategoryThreshold] = {}
        scores_by_category: Dict[str, List[float]] = {}

        for cat, cat_records in sorted(records_by_cat.items()):
            if cat not in models:
                logger.warning("No model supplied for category '%s'; skipping calibration.", cat)
                continue

            model = models[cat]
            if not model.is_fitted:
                raise CalibrationError(f"Cannot calibrate threshold for unfitted model '{cat}'.")

            # Collect normal scores
            cat_scores: List[float] = []
            for rec in cat_records:
                img_path = root / rec["image_path"]
                prep = preprocessor.preprocess(img_path)
                tensor = prep.tensor.unsqueeze(0).to(model.device)
                pred = model.predict(tensor)
                cat_scores.append(pred.image_score)

            scores_by_category[cat] = cat_scores
            art_path = model_artifact_paths.get(cat) if model_artifact_paths else None
            sha256 = self._compute_sha256(art_path) if art_path else None

            thresh = self.compute_threshold_from_scores(
                category=cat,
                scores=cat_scores,
                model_artifact_sha256=sha256,
            )
            category_thresholds[cat] = thresh

        return CalibrationResult(
            calibration_id="patchcore_val_calibration",
            calibrated_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            dataset_split=data.get("split_name", "val"),
            protocol=data.get("protocol", "Protocol A"),
            config=self.config,
            category_thresholds=category_thresholds,
            metadata={
                "source_manifest": str(p_manifest),
                "total_calibration_images": sum(t.num_calibration_samples for t in category_thresholds.values()),
                "nominal_fpr_target": self.config.nominal_fpr_target,
                "quantile_method": self.config.quantile_method,
                "scores_by_category": scores_by_category,
            },
        )


# ---------------------------------------------------------------------------
# Operational Decision Policy
# ---------------------------------------------------------------------------

class PatchCoreDecisionPolicy:
    """Operational decision policy executing category-specific calibrated anomaly evaluation."""

    def __init__(
        self,
        thresholds: Union[CalibrationResult, Dict[str, CategoryThreshold], Dict[str, float]],
    ) -> None:
        """Initializes the decision policy with calibrated category thresholds.

        Args:
            thresholds: CalibrationResult, or category-to-CategoryThreshold/float mapping.

        Raises:
            InvalidThresholdError: If thresholds mapping is empty, contains unapproved
                categories, or contains non-finite values.
        """
        self._thresholds: Dict[str, float] = {}
        self._category_thresholds: Dict[str, CategoryThreshold] = {}
        self._metadata: Dict[str, Any] = {}

        if isinstance(thresholds, CalibrationResult):
            raw_items: Sequence[Tuple[str, Union[CategoryThreshold, float]]] = list(
                thresholds.category_thresholds.items()
            )
            self._metadata = dict(thresholds.metadata)
            self._metadata.setdefault("nominal_fpr_target", thresholds.config.nominal_fpr_target)
            self._metadata.setdefault("quantile_method", thresholds.config.quantile_method)
            self._metadata.setdefault("dataset_split", thresholds.dataset_split)
            self._metadata.setdefault("protocol", thresholds.protocol)
        elif isinstance(thresholds, dict):
            raw_items = list(thresholds.items())
        else:
            raise TypeError(f"Unsupported thresholds container: {type(thresholds)}")

        if not raw_items:
            raise InvalidThresholdError(
                "Cannot initialize PatchCoreDecisionPolicy with an empty threshold mapping."
            )

        for cat, val in raw_items:
            if not isinstance(cat, str) or not cat.strip():
                raise InvalidThresholdError(f"Category key must be a non-empty string, got {cat!r}")
            norm_cat = cat.strip().lower()
            if norm_cat not in APPROVED_CATEGORIES:
                raise InvalidThresholdError(
                    f"Category '{cat}' is not in approved {APPROVED_CATEGORIES}"
                )

            if isinstance(val, CategoryThreshold):
                if val.category.strip().lower() != norm_cat:
                    raise InvalidThresholdError(
                        f"CategoryThreshold key '{norm_cat}' mismatches entry category '{val.category}'"
                    )
                f_val = _validate_finite_number(val.threshold, "threshold", norm_cat)
                self._thresholds[norm_cat] = f_val
                self._category_thresholds[norm_cat] = val
            elif isinstance(val, (int, float)) and not isinstance(val, bool):
                f_val = _validate_finite_number(val, "threshold", norm_cat)
                self._thresholds[norm_cat] = f_val
            else:
                raise TypeError(f"Unsupported threshold value type for category '{cat}': {type(val)}")

    @property
    def thresholds(self) -> Dict[str, float]:
        """Returns defensive copy of calibrated thresholds."""
        return dict(self._thresholds)

    @property
    def category_thresholds(self) -> Dict[str, CategoryThreshold]:
        """Returns defensive copy of detailed CategoryThreshold records, if available."""
        return dict(self._category_thresholds)

    @property
    def metadata(self) -> Dict[str, Any]:
        """Returns defensive copy of calibration metadata."""
        return dict(self._metadata)

    def get_category_threshold(self, category: str) -> Optional[CategoryThreshold]:
        """Returns detailed CategoryThreshold metadata for a category, if available."""
        if not isinstance(category, str):
            return None
        return self._category_thresholds.get(category.strip().lower())

    def evaluate(self, category: str, anomaly_score: float) -> InspectionDecision:
        """Evaluates whether an anomaly score exceeds the calibrated category threshold.

        Args:
            category: Product category name ('bottle', 'metal_nut', 'tile').
            anomaly_score: Continuous query image anomaly score.

        Returns:
            InspectionDecision containing boolean flag and decision margin.

        Raises:
            InvalidThresholdError: If category is unknown, unconfigured, or anomaly_score is non-finite.
        """
        if not isinstance(category, str):
            raise InvalidThresholdError(f"Category must be a string, got {type(category)}")

        norm_cat = category.strip().lower()
        if norm_cat not in APPROVED_CATEGORIES:
            raise InvalidThresholdError(
                f"Unknown category '{category}'. Approved categories are {APPROVED_CATEGORIES}"
            )

        if norm_cat not in self._thresholds:
            raise InvalidThresholdError(
                f"No calibrated threshold configured for category '{norm_cat}'. "
                f"Configured categories: {list(self._thresholds.keys())}"
            )

        score = _validate_finite_number(anomaly_score, "anomaly_score", norm_cat)
        thresh = self._thresholds[norm_cat]
        is_anom = bool(score > thresh)
        margin = float(score - thresh)

        return InspectionDecision(
            category=norm_cat,
            anomaly_score=score,
            threshold=thresh,
            is_anomaly=is_anom,
            confidence_margin=margin,
        )
