"""VisionInspect AI — Quality Control Domain Exceptions."""

from __future__ import annotations


class QualityControlError(Exception):
    """Base exception for deterministic QC policy and evaluation errors."""


class QCCategoryMismatchError(QualityControlError):
    """Raised when evidence, model outputs, or QC policies belong to different categories."""


class InvalidQCEvidenceError(QualityControlError):
    """Raised when inference evidence contains invalid shapes, non-finite values, or broken invariants."""


class QCPolicyNotFoundError(QualityControlError, FileNotFoundError):
    """Raised when a category-specific QC policy YAML file does not exist."""


class InvalidQCPolicyError(QualityControlError):
    """Raised when a QC policy YAML fails strict schema or parameter completeness checks."""


class QCProtocolError(QualityControlError):
    """Raised when evidence references an unsupported or unknown ML protocol."""


class QCEvaluationError(QualityControlError, RuntimeError):
    """Raised on unrecoverable internal errors during QC rule orchestration."""
