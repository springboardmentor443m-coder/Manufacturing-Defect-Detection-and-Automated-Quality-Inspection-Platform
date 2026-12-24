"""VisionInspect AI — Cryptographically Verified Model Registry.

Resolves and verifies Protocol B PatchCore and calibrated U-Net artifacts per approved
category using YAML configuration metadata and authoritative JSON calibration reports,
without importing PyTorch, deserializing model checkpoints, or mutating filesystem state.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import yaml

from src.core.config import ALLOWED_PATCHCORE_PROTOCOLS, Settings, get_settings

APPROVED_CATEGORIES: Tuple[str, ...] = ("bottle", "metal_nut", "tile")
EXPECTED_PROTOCOL_B_CALIB_NAME: str = "protocol_b_supervised_unet"
EXPECTED_PROTOCOL_A_CALIB_NAME: str = "protocol a"


# ---------------------------------------------------------------------------
# Exception Hierarchy
# ---------------------------------------------------------------------------

class RegistryError(Exception):
    """Base exception for model registry configuration and verification errors."""


class UnknownCategoryError(RegistryError, ValueError):
    """Raised when an unapproved, empty, or unknown product category is requested."""


class ArtifactNotFoundError(RegistryError, FileNotFoundError):
    """Raised when a required configuration, model artifact, or metadata file is missing."""


class ArtifactIntegrityError(RegistryError):
    """Raised when SHA-256 digests, calibration metadata, or thresholds fail validation."""


class ProtocolConfigurationError(RegistryError, ValueError):
    """Raised when PatchCore protocol selection or metadata violates protocol isolation."""


class InvalidArtifactPathError(RegistryError, ValueError):
    """Raised when an artifact path attempts traversal or escapes the approved root."""


# ---------------------------------------------------------------------------
# Immutable Metadata & Manifest Contracts
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PreprocessingMetadata:
    """Verified image preprocessing parameters shared across category models."""

    color_space: str
    input_width: int
    input_height: int
    mean: Tuple[float, float, float]
    std: Tuple[float, float, float]


@dataclass(frozen=True)
class PatchCoreArtifactManifest:
    """Resolved PatchCore artifact metadata for a single category and active protocol."""

    category: str
    protocol: str
    backbone: str
    score_space: str
    artifact_path: Path
    calibration_path: Path
    expected_sha256: str
    verified_sha256: Optional[str] = None
    calibrated_threshold: Optional[float] = None
    calibration_protocol: Optional[str] = None


@dataclass(frozen=True)
class UNetArtifactManifest:
    """Resolved calibrated U-Net artifact metadata for a single category."""

    category: str
    backbone: str
    score_space: str
    checkpoint_path: Path
    validation_metrics_path: Path
    threshold_sweep_path: Path
    validation_threshold: float
    expected_sha256: str
    verified_sha256: Optional[str] = None


@dataclass(frozen=True)
class CategoryModelConfig:
    """Immutable category-level configuration resolved by ModelRegistry."""

    category: str
    active_protocol: str
    preprocessing: PreprocessingMetadata
    patchcore: PatchCoreArtifactManifest
    unet: UNetArtifactManifest


@dataclass(frozen=True)
class VerificationResult:
    """Cryptographic and metadata verification result for a single category."""

    category: str
    active_protocol: str
    verified: bool
    patchcore_sha256: str
    unet_sha256: str
    patchcore_threshold: float
    unet_threshold: float
    verified_files: Tuple[Path, ...]


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------

def _normalize_category(category: str) -> str:
    if not isinstance(category, str) or not category.strip():
        raise UnknownCategoryError(
            f"Category must be a non-empty string in {APPROVED_CATEGORIES}."
        )
    norm = category.strip().lower()
    if norm not in APPROVED_CATEGORIES:
        raise UnknownCategoryError(
            f"Unsupported category '{category}'. Approved categories are: {APPROVED_CATEGORIES}."
        )
    return norm


def _normalize_protocol(protocol: str) -> str:
    if not isinstance(protocol, str) or not protocol.strip():
        raise ProtocolConfigurationError(
            f"Protocol must be a non-empty string in {ALLOWED_PATCHCORE_PROTOCOLS}."
        )
    norm = protocol.strip().lower()
    if norm not in ALLOWED_PATCHCORE_PROTOCOLS:
        raise ProtocolConfigurationError(
            f"Unsupported PatchCore protocol '{protocol}'. Expected one of {ALLOWED_PATCHCORE_PROTOCOLS}."
        )
    return norm


def _compute_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def _validate_sha256_hex(value: Any, *, field_label: str) -> str:
    if not isinstance(value, str) or len(value.strip()) != 64:
        raise ArtifactIntegrityError(
            f"Invalid SHA-256 format for '{field_label}'."
        )
    cleaned = value.strip().lower()
    try:
        int(cleaned, 16)
    except ValueError as exc:
        raise ArtifactIntegrityError(
            f"Non-hex SHA-256 characters in '{field_label}'."
        ) from exc
    return cleaned


def _validate_finite_float(value: Any, *, field_label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ArtifactIntegrityError(f"Expected numeric value for '{field_label}'.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ArtifactIntegrityError(f"Non-finite value for '{field_label}'.")
    return fval


def _resolve_safe_path(
    raw_path: Any,
    *,
    project_root: Path,
    approved_root: Path,
    field_label: str,
) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise InvalidArtifactPathError(f"Missing or empty path for '{field_label}'.")

    raw_text = raw_path.strip()
    candidate_raw = Path(raw_text)

    if ".." in candidate_raw.parts:
        raise InvalidArtifactPathError(
            f"Parent directory traversal rejected in path '{raw_text}' for '{field_label}'."
        )

    approved_resolved = approved_root.resolve(strict=False)
    project_resolved = project_root.resolve(strict=False)

    if candidate_raw.is_absolute():
        resolved = candidate_raw.resolve(strict=False)
    else:
        resolved = (project_resolved / candidate_raw).resolve(strict=False)

    if not resolved.is_relative_to(approved_resolved):
        raise InvalidArtifactPathError(
            f"Resolved path '{resolved}' escapes approved root '{approved_resolved}' for '{field_label}'."
        )
    return resolved


def _load_json_dict(path: Path, *, label: str) -> Dict[str, Any]:
    if not path.is_file():
        raise ArtifactNotFoundError(f"Missing {label} file: '{path}'.")
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArtifactIntegrityError(
            f"Malformed JSON in {label} ('{path}'): {exc}"
        ) from exc
    if not isinstance(parsed, dict):
        raise ArtifactIntegrityError(
            f"Expected JSON object in {label} ('{path}'), got {type(parsed).__name__}."
        )
    return parsed


def _select_patchcore_block(
    raw_pc: Mapping[str, Any],
    *,
    active_protocol: str,
    category: str,
) -> Mapping[str, Any]:
    """Selects protocol-specific PatchCore metadata without ever falling back across protocols."""
    protocols_map = raw_pc.get("protocols")
    if isinstance(protocols_map, Mapping) and active_protocol in protocols_map:
        selected = protocols_map[active_protocol]
        if not isinstance(selected, Mapping):
            raise ProtocolConfigurationError(
                f"Invalid 'patchcore.protocols.{active_protocol}' block for category '{category}'."
            )
        return selected

    default_proto = str(raw_pc.get("default_protocol", "")).strip().lower()
    if default_proto == active_protocol:
        return raw_pc

    raise ProtocolConfigurationError(
        f"PatchCore protocol '{active_protocol}' is not configured for category '{category}'. "
        f"Configured default_protocol={default_proto!r}; cross-protocol fallback is forbidden."
    )


def _check_protocol_path_isolation(artifact_path: Path, calibration_path: Path, *, active_protocol: str) -> None:
    for p_obj in (artifact_path, calibration_path):
        parts_lower = {p.lower() for p in p_obj.parts}
        if active_protocol == "protocol_b" and "patchcore" in parts_lower and "patchcore_protocol_b" not in parts_lower:
            raise ProtocolConfigurationError(
                f"Protocol B cannot reference Protocol A artifact directories: '{p_obj}'."
            )
        if active_protocol == "protocol_a" and "patchcore_protocol_b" in parts_lower:
            raise ProtocolConfigurationError(
                f"Protocol A cannot reference Protocol B artifact directories: '{p_obj}'."
            )


# ---------------------------------------------------------------------------
# ModelRegistry
# ---------------------------------------------------------------------------

class ModelRegistry:
    """Centralized, cryptographically verified metadata registry for VisionInspect AI."""

    def __init__(
        self,
        *,
        project_root: Path,
        category_config_dir: Path,
        model_artifact_root: Path,
        reports_artifact_root: Path,
        active_protocol: str = "protocol_b",
    ) -> None:
        self._project_root = project_root.resolve(strict=False)
        self._category_config_dir = category_config_dir.resolve(strict=False)
        self._model_artifact_root = model_artifact_root.resolve(strict=False)
        self._reports_artifact_root = reports_artifact_root.resolve(strict=False)
        self._active_protocol = _normalize_protocol(active_protocol)

        self._configs: Dict[str, CategoryModelConfig] = {}
        self._load_all_categories()

    @classmethod
    def from_settings(
        cls,
        settings: Optional[Settings] = None,
        *,
        project_root: Optional[Union[str, Path]] = None,
        category_config_dir: Optional[Union[str, Path]] = None,
        reports_artifact_root: Optional[Union[str, Path]] = None,
        protocol: Optional[str] = None,
    ) -> ModelRegistry:
        """Builds a ModelRegistry from centralized runtime Settings without loading checkpoints."""
        cfg = settings if settings is not None else get_settings()
        root = Path(project_root) if project_root is not None else Path.cwd()
        resolved_root = root.resolve(strict=False)

        cat_dir = (
            Path(category_config_dir)
            if category_config_dir is not None
            else (resolved_root / "configs" / "categories")
        )
        if not cat_dir.is_absolute():
            cat_dir = resolved_root / cat_dir

        model_root = (
            cfg.MODEL_ARTIFACT_ROOT
            if cfg.MODEL_ARTIFACT_ROOT.is_absolute()
            else (resolved_root / cfg.MODEL_ARTIFACT_ROOT)
        )
        reports_root = (
            Path(reports_artifact_root)
            if reports_artifact_root is not None
            else (model_root.parent / "reports")
        )
        if not reports_root.is_absolute():
            reports_root = resolved_root / reports_root

        active_proto = protocol if protocol is not None else cfg.PATCHCORE_PROTOCOL
        return cls(
            project_root=resolved_root,
            category_config_dir=cat_dir,
            model_artifact_root=model_root,
            reports_artifact_root=reports_root,
            active_protocol=active_proto,
        )

    @property
    def active_protocol(self) -> str:
        """Returns the active PatchCore evaluation/serving protocol."""
        return self._active_protocol

    @property
    def model_artifact_root(self) -> Path:
        """Returns resolved approved root for model checkpoints and calibration artifacts."""
        return self._model_artifact_root

    @property
    def reports_artifact_root(self) -> Path:
        """Returns resolved approved root for validation threshold reports."""
        return self._reports_artifact_root

    def list_categories(self) -> Tuple[str, ...]:
        """Returns sorted tuple of registered approved category names."""
        return tuple(self._configs.keys())

    def get_category_config(self, category: str) -> CategoryModelConfig:
        """Returns immutable CategoryModelConfig for an approved category."""
        norm_cat = _normalize_category(category)
        return self._configs[norm_cat]

    def get_artifact_manifest(self, category: str) -> CategoryModelConfig:
        """Alias returning immutable artifact manifest metadata for a category."""
        return self.get_category_config(category)

    def _load_all_categories(self) -> None:
        if not self._category_config_dir.is_dir():
            raise ArtifactNotFoundError(
                f"Category configuration directory does not exist: '{self._category_config_dir}'."
            )
        for cat in APPROVED_CATEGORIES:
            self._configs[cat] = self._parse_category_yaml(cat)

    def _parse_category_yaml(self, category: str) -> CategoryModelConfig:
        yaml_path = self._category_config_dir / f"{category}.yaml"
        if not yaml_path.is_file():
            raise ArtifactNotFoundError(
                f"Missing category configuration YAML for '{category}': '{yaml_path}'."
            )

        try:
            raw_obj = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
            raise ArtifactIntegrityError(
                f"Failed to parse category YAML '{yaml_path}': {exc}"
            ) from exc

        if not isinstance(raw_obj, dict):
            raise ArtifactIntegrityError(
                f"Category YAML '{yaml_path}' must decode to a mapping."
            )

        yaml_cat = raw_obj.get("category")
        if not isinstance(yaml_cat, str) or yaml_cat.strip().lower() != category:
            raise ArtifactIntegrityError(
                f"Category mismatch in '{yaml_path}': expected '{category}', got {yaml_cat!r}."
            )

        # Preprocessing
        raw_pre = raw_obj.get("preprocessing")
        if not isinstance(raw_pre, Mapping):
            raise ArtifactIntegrityError(f"Missing 'preprocessing' block in '{yaml_path}'.")
        raw_size = raw_pre.get("input_size", {})
        raw_norm = raw_pre.get("normalization", {})
        mean = raw_norm.get("mean")
        std = raw_norm.get("std")
        if (
            not isinstance(mean, list)
            or not isinstance(std, list)
            or len(mean) != 3
            or len(std) != 3
        ):
            raise ArtifactIntegrityError(
                f"Invalid preprocessing normalization vectors in '{yaml_path}'."
            )
        preprocessing = PreprocessingMetadata(
            color_space=str(raw_pre.get("color_space", "RGB")),
            input_width=int(raw_size["width"]),
            input_height=int(raw_size["height"]),
            mean=tuple(_validate_finite_float(v, field_label=f"{category}.mean") for v in mean),  # type: ignore[arg-type]
            std=tuple(_validate_finite_float(v, field_label=f"{category}.std") for v in std),  # type: ignore[arg-type]
        )

        # PatchCore (strict protocol selection)
        raw_pc_root = raw_obj.get("patchcore")
        if not isinstance(raw_pc_root, Mapping):
            raise ArtifactIntegrityError(f"Missing 'patchcore' block in '{yaml_path}'.")
        raw_pc = _select_patchcore_block(
            raw_pc_root,
            active_protocol=self._active_protocol,
            category=category,
        )
        pc_score_space = str(raw_pc.get("score_space", "")).strip()
        if "prob" in pc_score_space.lower() or not pc_score_space:
            raise ArtifactIntegrityError(
                f"Invalid PatchCore score_space {pc_score_space!r} in '{yaml_path}'; "
                "PatchCore distances must never be labeled as probabilities."
            )

        pc_artifact_path = _resolve_safe_path(
            raw_pc.get("artifact_path"),
            project_root=self._project_root,
            approved_root=self._model_artifact_root,
            field_label=f"{category}.patchcore.artifact_path",
        )
        pc_calib_path = _resolve_safe_path(
            raw_pc.get("calibration_path"),
            project_root=self._project_root,
            approved_root=self._model_artifact_root,
            field_label=f"{category}.patchcore.calibration_path",
        )
        _check_protocol_path_isolation(
            pc_artifact_path,
            pc_calib_path,
            active_protocol=self._active_protocol,
        )
        pc_sha = _validate_sha256_hex(
            raw_pc.get("checkpoint_sha256"),
            field_label=f"{category}.patchcore.checkpoint_sha256",
        )
        patchcore = PatchCoreArtifactManifest(
            category=category,
            protocol=self._active_protocol,
            backbone=str(raw_pc.get("backbone", raw_pc_root.get("backbone", "resnet18"))),
            score_space=pc_score_space,
            artifact_path=pc_artifact_path,
            calibration_path=pc_calib_path,
            expected_sha256=pc_sha,
        )

        # U-Net
        raw_unet = raw_obj.get("unet")
        if not isinstance(raw_unet, Mapping):
            raise ArtifactIntegrityError(f"Missing 'unet' block in '{yaml_path}'.")
        unet_ckpt_path = _resolve_safe_path(
            raw_unet.get("checkpoint_path"),
            project_root=self._project_root,
            approved_root=self._model_artifact_root,
            field_label=f"{category}.unet.checkpoint_path",
        )
        unet_val_path = _resolve_safe_path(
            raw_unet.get("validation_metrics_path"),
            project_root=self._project_root,
            approved_root=self._reports_artifact_root,
            field_label=f"{category}.unet.validation_metrics_path",
        )
        raw_sweep = raw_unet.get("threshold_sweep_path")
        if raw_sweep is None:
            raw_sweep = str(Path(raw_unet["validation_metrics_path"]).parent / "threshold_sweep.json")
        unet_sweep_path = _resolve_safe_path(
            raw_sweep,
            project_root=self._project_root,
            approved_root=self._reports_artifact_root,
            field_label=f"{category}.unet.threshold_sweep_path",
        )
        unet_thresh = _validate_finite_float(
            raw_unet.get("validation_threshold"),
            field_label=f"{category}.unet.validation_threshold",
        )
        if not (0.0 <= unet_thresh <= 1.0):
            raise ArtifactIntegrityError(
                f"U-Net threshold must lie in [0.0, 1.0], got {unet_thresh} for '{category}'."
            )
        unet_sha = _validate_sha256_hex(
            raw_unet.get("checkpoint_sha256"),
            field_label=f"{category}.unet.checkpoint_sha256",
        )
        unet = UNetArtifactManifest(
            category=category,
            backbone=str(raw_unet.get("backbone", "resnet18")),
            score_space=str(raw_unet.get("score_space", "sigmoid_pixel_probability")),
            checkpoint_path=unet_ckpt_path,
            validation_metrics_path=unet_val_path,
            threshold_sweep_path=unet_sweep_path,
            validation_threshold=unet_thresh,
            expected_sha256=unet_sha,
        )

        return CategoryModelConfig(
            category=category,
            active_protocol=self._active_protocol,
            preprocessing=preprocessing,
            patchcore=patchcore,
            unet=unet,
        )

    def _verify_patchcore(self, manifest: PatchCoreArtifactManifest) -> Tuple[str, float, str]:
        if not manifest.artifact_path.is_file():
            raise ArtifactNotFoundError(
                f"Missing PatchCore artifact for '{manifest.category}': '{manifest.artifact_path}'."
            )
        actual_sha = _compute_sha256(manifest.artifact_path)
        if actual_sha != manifest.expected_sha256:
            raise ArtifactIntegrityError(
                f"PatchCore SHA-256 mismatch for '{manifest.category}': "
                f"expected {manifest.expected_sha256}, actual {actual_sha}."
            )

        calib = _load_json_dict(
            manifest.calibration_path,
            label=f"PatchCore calibration ({manifest.category})",
        )
        split = str(calib.get("dataset_split", "")).strip().lower()
        if split != "val":
            raise ProtocolConfigurationError(
                f"Invalid calibration dataset_split {split!r} in '{manifest.calibration_path}'; expected 'val'."
            )

        calib_proto = str(calib.get("protocol", "")).strip().lower()
        if self._active_protocol == "protocol_b" and calib_proto != EXPECTED_PROTOCOL_B_CALIB_NAME:
            raise ProtocolConfigurationError(
                f"Protocol B verification rejected calibration protocol {calib.get('protocol')!r} "
                f"in '{manifest.calibration_path}'."
            )
        if self._active_protocol == "protocol_a" and calib_proto != EXPECTED_PROTOCOL_A_CALIB_NAME:
            raise ProtocolConfigurationError(
                f"Protocol A verification rejected calibration protocol {calib.get('protocol')!r} "
                f"in '{manifest.calibration_path}'."
            )

        entries = calib.get("category_thresholds")
        if not isinstance(entries, Mapping):
            entries = calib.get("categories")
        if not isinstance(entries, Mapping) or manifest.category not in entries:
            raise ArtifactIntegrityError(
                f"Calibration artifact '{manifest.calibration_path}' is missing category '{manifest.category}'."
            )

        cat_entry = entries[manifest.category]
        if not isinstance(cat_entry, Mapping):
            raise ArtifactIntegrityError(
                f"Invalid calibration entry for '{manifest.category}' in '{manifest.calibration_path}'."
            )
        calib_sha = _validate_sha256_hex(
            cat_entry.get("model_artifact_sha256"),
            field_label=f"{manifest.category}.calibration.model_artifact_sha256",
        )
        if calib_sha != actual_sha:
            raise ArtifactIntegrityError(
                f"PatchCore calibration SHA-256 mismatch for '{manifest.category}': "
                f"artifact={actual_sha}, calibration={calib_sha}."
            )

        pc_thresh = _validate_finite_float(
            cat_entry.get("threshold"),
            field_label=f"{manifest.category}.calibration.threshold",
        )
        return actual_sha, pc_thresh, str(calib["protocol"])

    def _verify_unet(self, manifest: UNetArtifactManifest) -> Tuple[str, float]:
        if not manifest.checkpoint_path.is_file():
            raise ArtifactNotFoundError(
                f"Missing U-Net checkpoint for '{manifest.category}': '{manifest.checkpoint_path}'."
            )
        actual_sha = _compute_sha256(manifest.checkpoint_path)
        if actual_sha != manifest.expected_sha256:
            raise ArtifactIntegrityError(
                f"U-Net SHA-256 mismatch for '{manifest.category}': "
                f"expected {manifest.expected_sha256}, actual {actual_sha}."
            )

        val_data = _load_json_dict(
            manifest.validation_metrics_path,
            label=f"U-Net validation_metrics ({manifest.category})",
        )
        sweep_data = _load_json_dict(
            manifest.threshold_sweep_path,
            label=f"U-Net threshold_sweep ({manifest.category})",
        )

        for label, payload in (("validation_metrics", val_data), ("threshold_sweep", sweep_data)):
            cat = str(payload.get("category", "")).strip().lower()
            if cat != manifest.category:
                raise ArtifactIntegrityError(
                    f"U-Net {label} category mismatch: expected '{manifest.category}', got {cat!r}."
                )
            split = str(payload.get("split_name", "")).strip().lower()
            if split != "val":
                raise ProtocolConfigurationError(
                    f"U-Net {label} invalid split_name {split!r}; expected 'val'."
                )

        report_ckpt_sha = _validate_sha256_hex(
            val_data.get("checkpoint_sha256"),
            field_label=f"{manifest.category}.validation_metrics.checkpoint_sha256",
        )
        if report_ckpt_sha != actual_sha:
            raise ArtifactIntegrityError(
                f"U-Net validation report checkpoint SHA-256 mismatch for '{manifest.category}': "
                f"checkpoint={actual_sha}, report={report_ckpt_sha}."
            )

        val_thresh = _validate_finite_float(
            val_data.get("threshold"),
            field_label=f"{manifest.category}.validation_metrics.threshold",
        )
        sweep_thresh = _validate_finite_float(
            sweep_data.get("best_threshold"),
            field_label=f"{manifest.category}.threshold_sweep.best_threshold",
        )
        if (
            abs(val_thresh - manifest.validation_threshold) > 1e-9
            or abs(sweep_thresh - manifest.validation_threshold) > 1e-9
        ):
            raise ArtifactIntegrityError(
                f"U-Net threshold mismatch for '{manifest.category}': "
                f"yaml={manifest.validation_threshold}, validation_metrics={val_thresh}, threshold_sweep={sweep_thresh}."
            )
        return actual_sha, val_thresh

    def verify_category(self, category: str) -> VerificationResult:
        """Verifies existence, cryptographic hashes, protocol isolation, and thresholds for a category."""
        cfg = self.get_category_config(category)
        pc_sha, pc_thresh, calib_proto = self._verify_patchcore(cfg.patchcore)
        unet_sha, unet_thresh = self._verify_unet(cfg.unet)

        verified_pc = replace(
            cfg.patchcore,
            verified_sha256=pc_sha,
            calibrated_threshold=pc_thresh,
            calibration_protocol=calib_proto,
        )
        verified_unet = replace(
            cfg.unet,
            verified_sha256=unet_sha,
        )
        self._configs[cfg.category] = replace(
            cfg,
            patchcore=verified_pc,
            unet=verified_unet,
        )

        return VerificationResult(
            category=cfg.category,
            active_protocol=self._active_protocol,
            verified=True,
            patchcore_sha256=pc_sha,
            unet_sha256=unet_sha,
            patchcore_threshold=pc_thresh,
            unet_threshold=unet_thresh,
            verified_files=(
                cfg.patchcore.artifact_path,
                cfg.patchcore.calibration_path,
                cfg.unet.checkpoint_path,
                cfg.unet.validation_metrics_path,
                cfg.unet.threshold_sweep_path,
            ),
        )

    def verify_all(self) -> Dict[str, VerificationResult]:
        """Deterministically verifies all approved categories and fails on any invalid artifact."""
        return {cat: self.verify_category(cat) for cat in APPROVED_CATEGORIES}
