# VisionInspect AI — Fail-Safe Quality Control (QC) Decision Engine

> **Illustrative Status Notice:** Sample policies and JSON examples in this document use **strictly synthetic evidence** for engineering illustration. All shipped category QC policies (`configs/quality/*.yaml`) are explicitly `UNCONFIGURED` (`policy_configured: false`, `UNAPPROVED_PENDING_ORG_SPEC`) until an organization supplies and approves its physical acceptance specifications. Neither sample policies nor ML benchmark metrics constitute certified ISO/ASME/factory quality standards.

---

## 1. QC Engine Architecture (`src/quality/`)

The Quality Control layer (`src/quality/`) is a pure, stateless domain decision subsystem completely decoupled from PyTorch checkpoint loading, FastAPI, PostgreSQL, OpenCV rendering, and network calls:

- `src/quality/enums.py` — `QCDisposition`, `QCOperationalStatus`, `ModelAvailability`, `ModelAgreementState`, `RuleOutcomeState`, `ReasonCode`.
- `src/quality/exceptions.py` — Domain exception hierarchy (`QualityControlError`, `QCCategoryMismatchError`, `InvalidQCEvidenceError`, `QCPolicyNotFoundError`, `InvalidQCPolicyError`, `QCProtocolError`, `QCEvaluationError`).
- `src/quality/models.py` — Strict Pydantic v2 (`ConfigDict(frozen=True, extra="forbid")`) evidence contracts (`PatchCoreEvidence`, `UNetEvidence`, `DefectComponentEvidence`, `InspectionEvidence`), Phase 5B adapter (`evidence_from_phase5b`), policy loader (`QCPolicyConfig`, `ConditionRuleConfig`, `load_qc_policy`), and `QCDecisionResult`.
- `src/quality/rules.py` — Independently testable evaluators for Rule A (PatchCore), Rule B (U-Net), Rule C (Model Agreement), and Rule D (Configured Policy Predicates).
- `src/quality/explanations.py` — Deterministic reason-code and human-readable audit narrative builder.
- `src/quality/decision_engine.py` — Stateless `QCDecisionEngine.evaluate(evidence, policy, timestamp_utc=...)`.

---

## 2. Model Inference vs. QC Disposition Contract

| Concept | Owner | Meaning |
| :--- | :--- | :--- |
| **Model Evidence** | Phase 5B (`PatchCoreRunner`, `UNetRunner`) | Objective measurements (`anomaly_score` distance, calibrated `is_anomaly` flag, sigmoid `probability_map`, calibrated binary mask, connected components in pixels). |
| **QC Disposition (`QCDisposition`)** | Phase 5C (`QCDecisionEngine`) | Application-level business routing: `PASS`, `REVIEW`, `REWORK`, `REJECT`, or fail-safe `UNDECIDED`. |
| **Operational Status (`QCOperationalStatus`)** | Phase 5C (`QCDecisionEngine`) | System execution context distinct from disposition: `DECISION_PRODUCED`, `POLICY_UNCONFIGURED`, `MODEL_UNAVAILABLE`, `DEGRADED_UNDECIDED`, `ERROR`. |

---

## 3. PatchCore Evidence Semantics
- `PatchCoreEvidence` preserves `anomaly_score` and `calibrated_threshold` in **unbounded Euclidean k-NN distance space** (`score_space="unbounded_euclidean_knn_distance"`).
- `QCDecisionEngine` consumes only the existing calibrated `is_anomaly` boolean (`anomaly_score > calibrated_threshold`) without converting distances to probabilities or inventing uncalibrated score bands.

---

## 4. U-Net Evidence Semantics
- `UNetEvidence` preserves `calibrated_pixel_threshold`, `has_defect_pixels`, `component_count`, `total_defect_pixels`, `defect_area_ratio_pct`, `largest_component_pixels`, `largest_component_area_ratio_pct`, and pixel bounding boxes.
- These are treated strictly as geometric pixel observations — **never** automatically mapped to defect subtype names, severity tiers (`MINOR`/`MODERATE`/`CRITICAL`), or uncalibrated millimeters/microns.

---

## 5. Model Agreement / Disagreement Classification (`ModelAgreementState`)
1. `BOTH_DETECTED` — PatchCore `is_anomaly=True` and U-Net `has_defect_pixels=True`.
2. `PATCHCORE_ONLY_ANOMALY` — PatchCore `is_anomaly=True` and U-Net `has_defect_pixels=False`.
3. `UNET_ONLY_DEFECT` — PatchCore `is_anomaly=False` and U-Net `has_defect_pixels=True`.
4. `NEITHER_DETECTED` — PatchCore `is_anomaly=False` and U-Net `has_defect_pixels=False`.
5. `PARTIAL_MODEL_UNAVAILABLE` — Exactly one model is unavailable or failed.
6. `NO_MODELS_AVAILABLE` — Neither model produced valid evidence.

Divergent outputs are never averaged or forced into agreement.

---

## 6. Policy Configuration Schema (`configs/quality/<category>.yaml`)
Strict schema (`extra="forbid"`) per approved category (`bottle`, `metal_nut`, `tile`):
- `schema_version`, `policy_version`, `category` (must match requested category — no silent fallback).
- `policy_configured` (`false` in repository defaults; `true` only when explicit rules & acceptance parameters are supplied).
- `approval_status`: `UNAPPROVED_PENDING_ORG_SPEC`, `SYNTHETIC_TEST_POLICY`, or `ORGANIZATION_APPROVED`.
- `required_models`: e.g. `["patchcore", "unet"]`.
- `on_disagreement_disposition`: optional `REVIEW` / `UNDECIDED`.
- `reject_rule`, `rework_rule`, `review_rule`, `acceptance_rule`: `ConditionRuleConfig` blocks.

---

## 7. Deterministic Precedence Order
1. Invalid input / category mismatch / unknown protocol → raise structured `QualityControlError`.
2. `NO_MODELS_AVAILABLE` → `UNDECIDED` (`MODEL_UNAVAILABLE` or `ERROR` if failed).
3. Any `required_models` member unavailable/failed → `UNDECIDED` (`MODEL_UNAVAILABLE` / `REQUIRED_MODEL_UNAVAILABLE`). Missing predictions can **never** satisfy negative anomaly checks or `PASS`.
4. `policy_configured == False` → `UNDECIDED` (`POLICY_UNCONFIGURED` / `QC_POLICY_UNCONFIGURED`).
5. Enabled rule missing predicates → `UNDECIDED` (`DEGRADED_UNDECIDED` / `POLICY_PARAMETER_MISSING`).
6. `reject_rule` matched → `REJECT`.
7. `rework_rule` matched → `REWORK`.
8. `review_rule` or configured disagreement routing matched → `REVIEW`.
9. `acceptance_rule` matched (all required negative checks verified on present models) → `PASS`.
10. Otherwise → `UNDECIDED` (`INSUFFICIENT_EVIDENCE`).

---

## 8. Fail-Safe Behavior: Exceptions vs. `UNDECIDED` Results

| Condition | Outcome | Details |
| :--- | :--- | :--- |
| Category mismatch, non-finite numbers (`NaN`/`Inf`), malformed mask, negative coordinates, unknown protocol, invalid/missing YAML | Raises structured `QualityControlError` subclass | Fails fast at validation boundary (`QCCategoryMismatchError`, `InvalidQCEvidenceError`, `QCProtocolError`, `QCPolicyNotFoundError`, `InvalidQCPolicyError`). |
| PatchCore failed, U-Net failed, both failed, partial dual failure | Returns `QCDisposition.UNDECIDED` (`MODEL_UNAVAILABLE` / `ERROR`) | Emits `REQUIRED_MODEL_UNAVAILABLE`, `PARTIAL_INFERENCE_FAILURE`, or `ALL_MODELS_UNAVAILABLE`. Never routes to `PASS`. |
| Shipped unconfigured repo YAML or missing parameters in enabled rule | Returns `QCDisposition.UNDECIDED` | Emits `QC_POLICY_UNCONFIGURED` or `POLICY_PARAMETER_MISSING`. |

---

## 9. Reason Codes (`ReasonCode`)
Emitted strictly when underlying evidence exists:
- `PATCHCORE_ANOMALY_DETECTED`, `PATCHCORE_NO_ANOMALY`
- `UNET_DEFECT_PIXELS_PRESENT`, `UNET_NO_DEFECT_PIXELS`
- `MODEL_AGREEMENT_ANOMALY`, `MODEL_AGREEMENT_NORMAL`, `MODEL_DISAGREEMENT`
- `REQUIRED_MODEL_UNAVAILABLE`, `ALL_MODELS_UNAVAILABLE`, `PARTIAL_INFERENCE_FAILURE`
- `QC_POLICY_UNCONFIGURED`, `POLICY_PARAMETER_MISSING`
- `CRITICAL_REJECTION_RULE_TRIGGERED`, `REWORK_RULE_TRIGGERED`, `REVIEW_RULE_TRIGGERED`
- `QC_ACCEPTANCE_CONDITIONS_MET`, `INSUFFICIENT_EVIDENCE`

---

## 10. Example Synthetic Decisions (Non-Production Illustrations Only)

> **Synthetic Notice:** The five examples below use fabricated `InspectionEvidence` and `SYNTHETIC_TEST_POLICY` thresholds solely to demonstrate engine outputs.

- **`PASS` (Synthetic):** Both models available (`is_anomaly=False`, `has_defect_pixels=False`), `model_agreement=NEITHER_DETECTED`, `acceptance_rule` satisfied → `disposition="PASS"`, `reason_codes=["PATCHCORE_NO_ANOMALY", "UNET_NO_DEFECT_PIXELS", "MODEL_AGREEMENT_NORMAL", "QC_ACCEPTANCE_CONDITIONS_MET"]`.
- **`REVIEW` (Synthetic Disagreement):** `is_anomaly=True` and `has_defect_pixels=False` (`PATCHCORE_ONLY_ANOMALY`), no critical reject matched, disagreement routes to `REVIEW` → `disposition="REVIEW"`, `reason_codes=["PATCHCORE_ANOMALY_DETECTED", "UNET_NO_DEFECT_PIXELS", "MODEL_DISAGREEMENT", "REVIEW_RULE_TRIGGERED"]`.
- **`REWORK` (Synthetic):** `is_anomaly=True`, `has_defect_pixels=True`, `defect_area_ratio_pct=1.25` within synthetic rework band and below critical threshold → `disposition="REWORK"`, `reason_codes=[..., "REWORK_RULE_TRIGGERED"]`.
- **`REJECT` (Synthetic):** `BOTH_DETECTED` with `defect_area_ratio_pct=8.5` triggering `reject_rule` → `disposition="REJECT"`, `reason_codes=[..., "CRITICAL_REJECTION_RULE_TRIGGERED"]`.
- **`UNDECIDED` (Shipped Unconfigured Policy or Model Failure):** Either `policy_configured=false` (`QC_POLICY_UNCONFIGURED`) or U-Net failed (`REQUIRED_MODEL_UNAVAILABLE`, `PARTIAL_INFERENCE_FAILURE`) → `disposition="UNDECIDED"`.

---

## 11. Organizational Onboarding Before Production Use
Before deploying Phase 5C into production for any manufacturing line:
1. Obtain documented quality engineering specifications defining acceptable defect-free criteria, rework tolerances, and scrap rejection criteria per physical product category (`bottle`, `metal_nut`, `tile`).
2. Populate explicit rule predicates in `configs/quality/<category>.yaml` with version bump (`policy_version`), set `policy_configured: true`, and update `approval_status: ORGANIZATION_APPROVED`.
3. Add category-specific integration tests verifying organizational rule tables without modifying ML checkpoint calibration artifacts.
