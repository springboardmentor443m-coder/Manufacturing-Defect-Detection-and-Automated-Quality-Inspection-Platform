"""VisionInspect AI — Quality Control Dispositions, States, and Reason Codes."""

from __future__ import annotations

from enum import Enum


class QCDisposition(str, Enum):
    """Configurable application-level quality control inspection outcomes.

    Note: These dispositions represent configurable decision engine outcomes and do
    not represent legally certified manufacturing acceptance standards unless backed
    by an organization-approved specification.
    """

    PASS = "PASS"
    REVIEW = "REVIEW"
    REWORK = "REWORK"
    REJECT = "REJECT"
    UNDECIDED = "UNDECIDED"


class QCOperationalStatus(str, Enum):
    """Execution and readiness status distinct from the business QCDisposition."""

    DECISION_PRODUCED = "DECISION_PRODUCED"
    POLICY_UNCONFIGURED = "POLICY_UNCONFIGURED"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    DEGRADED_UNDECIDED = "DEGRADED_UNDECIDED"
    ERROR = "ERROR"


class ModelAvailability(str, Enum):
    """Runtime execution state of an individual ML model pipeline."""

    AVAILABLE = "AVAILABLE"
    UNAVAILABLE = "UNAVAILABLE"
    FAILED = "FAILED"


class ModelAgreementState(str, Enum):
    """Explicit classification of agreement between PatchCore and U-Net evidence."""

    BOTH_DETECTED = "BOTH_DETECTED"
    PATCHCORE_ONLY_ANOMALY = "PATCHCORE_ONLY_ANOMALY"
    UNET_ONLY_DEFECT = "UNET_ONLY_DEFECT"
    NEITHER_DETECTED = "NEITHER_DETECTED"
    PARTIAL_MODEL_UNAVAILABLE = "PARTIAL_MODEL_UNAVAILABLE"
    NO_MODELS_AVAILABLE = "NO_MODELS_AVAILABLE"


class RuleOutcomeState(str, Enum):
    """Execution outcome for a single QC rule evaluation."""

    TRIGGERED = "TRIGGERED"
    NOT_TRIGGERED = "NOT_TRIGGERED"
    SKIPPED = "SKIPPED"


class ReasonCode(str, Enum):
    """Auditable, machine-readable reason codes tied strictly to observed evidence."""

    PATCHCORE_ANOMALY_DETECTED = "PATCHCORE_ANOMALY_DETECTED"
    PATCHCORE_NO_ANOMALY = "PATCHCORE_NO_ANOMALY"
    UNET_DEFECT_PIXELS_PRESENT = "UNET_DEFECT_PIXELS_PRESENT"
    UNET_NO_DEFECT_PIXELS = "UNET_NO_DEFECT_PIXELS"
    MODEL_AGREEMENT_ANOMALY = "MODEL_AGREEMENT_ANOMALY"
    MODEL_AGREEMENT_NORMAL = "MODEL_AGREEMENT_NORMAL"
    MODEL_DISAGREEMENT = "MODEL_DISAGREEMENT"
    REQUIRED_MODEL_UNAVAILABLE = "REQUIRED_MODEL_UNAVAILABLE"
    ALL_MODELS_UNAVAILABLE = "ALL_MODELS_UNAVAILABLE"
    PARTIAL_INFERENCE_FAILURE = "PARTIAL_INFERENCE_FAILURE"
    QC_POLICY_UNCONFIGURED = "QC_POLICY_UNCONFIGURED"
    POLICY_PARAMETER_MISSING = "POLICY_PARAMETER_MISSING"
    CRITICAL_REJECTION_RULE_TRIGGERED = "CRITICAL_REJECTION_RULE_TRIGGERED"
    REWORK_RULE_TRIGGERED = "REWORK_RULE_TRIGGERED"
    REVIEW_RULE_TRIGGERED = "REVIEW_RULE_TRIGGERED"
    QC_ACCEPTANCE_CONDITIONS_MET = "QC_ACCEPTANCE_CONDITIONS_MET"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
