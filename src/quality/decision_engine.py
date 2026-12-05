"""VisionInspect AI — Pure Fail-Safe Quality Control Decision Engine."""

from __future__ import annotations

import datetime
from typing import Dict, List, Optional, Tuple

from src.quality.enums import (
    ModelAgreementState,
    QCDisposition,
    QCOperationalStatus,
    RuleOutcomeState,
)
from src.quality.exceptions import (
    InvalidQCEvidenceError,
    QCCategoryMismatchError,
    QCEvaluationError,
    QualityControlError,
)
from src.quality.explanations import (
    build_evidence_summary,
    build_model_identities,
    build_reason_codes_and_explanation,
)
from src.quality.models import (
    InspectionEvidence,
    QCDecisionResult,
    QCPolicyConfig,
    RuleEvaluationRecord,
)
from src.quality.rules import (
    evaluate_condition_rule,
    evaluate_model_agreement_rule,
    evaluate_patchcore_rule,
    evaluate_unet_rule,
)


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


class QCDecisionEngine:
    """Pure, stateless, deterministic Quality Control policy adjudicator.

    Enforces strict precedence:
      1. Invalid evidence or category mismatch -> raises structured QualityControlError.
      2. No available models -> UNDECIDED (MODEL_UNAVAILABLE / ERROR).
      3. Any required model unavailable/failed -> UNDECIDED (MODEL_UNAVAILABLE).
      4. Policy unconfigured (`policy_configured=False`) -> UNDECIDED (POLICY_UNCONFIGURED).
      5. Enabled policy rule missing parameters -> UNDECIDED (DEGRADED_UNDECIDED).
      6. Reject rule matched -> REJECT.
      7. Rework rule matched -> REWORK.
      8. Review / disagreement rule matched -> REVIEW.
      9. Acceptance conditions satisfied -> PASS.
     10. Fallback -> UNDECIDED.
    """

    def evaluate(
        self,
        evidence: InspectionEvidence,
        policy: QCPolicyConfig,
        *,
        timestamp_utc: Optional[str] = None,
    ) -> QCDecisionResult:
        if not isinstance(evidence, InspectionEvidence):
            raise InvalidQCEvidenceError(
                f"Expected InspectionEvidence, got {type(evidence).__name__}."
            )
        if not isinstance(policy, QCPolicyConfig):
            raise QCEvaluationError(
                f"Expected QCPolicyConfig, got {type(policy).__name__}."
            )
        if evidence.category != policy.category:
            raise QCCategoryMismatchError(
                f"Cannot apply '{policy.category}' QC policy to '{evidence.category}' evidence."
            )

        decided_at = timestamp_utc if timestamp_utc is not None else _utc_now_iso()

        try:
            return self._evaluate_internal(evidence, policy, decided_at=decided_at)
        except QualityControlError:
            raise
        except Exception as exc:
            raise QCEvaluationError(
                f"Unexpected internal failure evaluating QC decision: {exc}"
            ) from exc

    def _evaluate_internal(
        self,
        evidence: InspectionEvidence,
        policy: QCPolicyConfig,
        *,
        decided_at: str,
    ) -> QCDecisionResult:
        # 1. Informational ML evidence rules (always safe, never fabricate signals)
        pc_rec = evaluate_patchcore_rule(evidence)
        un_rec = evaluate_unet_rule(evidence)
        agreement, agree_rec = evaluate_model_agreement_rule(evidence)

        rule_records: List[RuleEvaluationRecord] = [pc_rec, un_rec, agree_rec]
        skipped_reasons: Dict[str, str] = {}
        for r in rule_records:
            if r.outcome == RuleOutcomeState.SKIPPED:
                skipped_reasons[r.rule_id] = r.reason

        # Check required model availability
        missing_required: List[str] = []
        for req_model in policy.required_models:
            if req_model == "patchcore" and (
                evidence.patchcore is None or not evidence.patchcore.available
            ):
                missing_required.append("patchcore")
            elif req_model == "unet" and (
                evidence.unet is None or not evidence.unet.available
            ):
                missing_required.append("unet")

        policy_rules = (
            (policy.reject_rule, QCDisposition.REJECT),
            (policy.rework_rule, QCDisposition.REWORK),
            (policy.review_rule, QCDisposition.REVIEW),
            (policy.acceptance_rule, QCDisposition.PASS),
        )

        # Gate 2 & 3: Missing / failed models fail closed to UNDECIDED
        if agreement == ModelAgreementState.NO_MODELS_AVAILABLE or missing_required:
            both_failed = bool(
                (evidence.patchcore is None or evidence.patchcore.failed)
                and (evidence.unet is None or evidence.unet.failed)
                and agreement == ModelAgreementState.NO_MODELS_AVAILABLE
            )
            op_status = (
                QCOperationalStatus.ERROR
                if both_failed
                else QCOperationalStatus.MODEL_UNAVAILABLE
            )
            skip_msg = (
                "Skipped because required model evidence is unavailable."
                if missing_required
                else "Skipped because no models produced valid evidence."
            )
            for cfg_rule, target_disp in policy_rules:
                rec = RuleEvaluationRecord(
                    rule_id=cfg_rule.rule_id,
                    outcome=RuleOutcomeState.SKIPPED,
                    target_disposition=target_disp,
                    matched=False,
                    reason=skip_msg,
                )
                rule_records.append(rec)
                skipped_reasons[rec.rule_id] = rec.reason

            return self._finalize(
                evidence=evidence,
                policy=policy,
                disposition=QCDisposition.UNDECIDED,
                operational_status=op_status,
                agreement=agreement,
                rule_records=rule_records,
                skipped_reasons=skipped_reasons,
                missing_required_models=tuple(missing_required),
                missing_policy_param_rules=(),
                decided_at=decided_at,
            )

        # Gate 4: Explicitly unconfigured policy fails closed to UNDECIDED
        if not policy.policy_configured:
            for cfg_rule, target_disp in policy_rules:
                rec = RuleEvaluationRecord(
                    rule_id=cfg_rule.rule_id,
                    outcome=RuleOutcomeState.SKIPPED,
                    target_disposition=target_disp,
                    matched=False,
                    reason="Category QC acceptance policy is not configured (pending organizational specification).",
                )
                rule_records.append(rec)
                skipped_reasons[rec.rule_id] = rec.reason

            return self._finalize(
                evidence=evidence,
                policy=policy,
                disposition=QCDisposition.UNDECIDED,
                operational_status=QCOperationalStatus.POLICY_UNCONFIGURED,
                agreement=agreement,
                rule_records=rule_records,
                skipped_reasons=skipped_reasons,
                missing_required_models=(),
                missing_policy_param_rules=(),
                decided_at=decided_at,
            )

        # Evaluate configured rules and detect missing parameters in enabled rules
        evaluated_policy_records: List[Tuple[QCDisposition, RuleEvaluationRecord]] = []
        missing_param_rules: List[str] = []

        for cfg_rule, target_disp in policy_rules:
            rec = evaluate_condition_rule(
                cfg_rule,
                evidence=evidence,
                agreement=agreement,
                target_disposition=target_disp,
            )
            rule_records.append(rec)
            evaluated_policy_records.append((target_disp, rec))
            if rec.outcome == RuleOutcomeState.SKIPPED:
                skipped_reasons[rec.rule_id] = rec.reason
                if rec.details.get("missing_parameter"):
                    missing_param_rules.append(rec.rule_id)

        # Optional explicit disagreement policy rule
        disagreement_rec: Optional[RuleEvaluationRecord] = None
        if (
            policy.on_disagreement_disposition is not None
            and agreement
            in (
                ModelAgreementState.PATCHCORE_ONLY_ANOMALY,
                ModelAgreementState.UNET_ONLY_DEFECT,
            )
        ):
            disagreement_rec = RuleEvaluationRecord(
                rule_id="rule_policy_disagreement_routing",
                outcome=RuleOutcomeState.TRIGGERED,
                target_disposition=policy.on_disagreement_disposition,
                matched=True,
                reason=f"Configured disagreement policy routed {agreement.value} to {policy.on_disagreement_disposition.value}.",
            )
            rule_records.append(disagreement_rec)

        # Gate 5: Fail closed if any enabled policy rule was missing parameters
        if missing_param_rules:
            return self._finalize(
                evidence=evidence,
                policy=policy,
                disposition=QCDisposition.UNDECIDED,
                operational_status=QCOperationalStatus.DEGRADED_UNDECIDED,
                agreement=agreement,
                rule_records=rule_records,
                skipped_reasons=skipped_reasons,
                missing_required_models=(),
                missing_policy_param_rules=tuple(missing_param_rules),
                decided_at=decided_at,
            )

        # Precedence 6..10: REJECT > REWORK > REVIEW (or disagreement) > PASS > UNDECIDED
        by_disp = {disp: rec for disp, rec in evaluated_policy_records}
        chosen = QCDisposition.UNDECIDED

        if by_disp[QCDisposition.REJECT].matched:
            chosen = QCDisposition.REJECT
        elif by_disp[QCDisposition.REWORK].matched:
            chosen = QCDisposition.REWORK
        elif by_disp[QCDisposition.REVIEW].matched:
            chosen = QCDisposition.REVIEW
        elif disagreement_rec is not None and disagreement_rec.matched:
            chosen = policy.on_disagreement_disposition or QCDisposition.REVIEW
        elif by_disp[QCDisposition.PASS].matched:
            # Double fail-safe guard: never return PASS if an acceptance rule checked an unavailable model
            chosen = QCDisposition.PASS

        return self._finalize(
            evidence=evidence,
            policy=policy,
            disposition=chosen,
            operational_status=QCOperationalStatus.DECISION_PRODUCED,
            agreement=agreement,
            rule_records=rule_records,
            skipped_reasons=skipped_reasons,
            missing_required_models=(),
            missing_policy_param_rules=(),
            decided_at=decided_at,
        )

    def _finalize(
        self,
        *,
        evidence: InspectionEvidence,
        policy: QCPolicyConfig,
        disposition: QCDisposition,
        operational_status: QCOperationalStatus,
        agreement: ModelAgreementState,
        rule_records: List[RuleEvaluationRecord],
        skipped_reasons: Dict[str, str],
        missing_required_models: Tuple[str, ...],
        missing_policy_param_rules: Tuple[str, ...],
        decided_at: str,
    ) -> QCDecisionResult:
        reason_codes, explanation, warnings = build_reason_codes_and_explanation(
            evidence=evidence,
            policy=policy,
            disposition=disposition,
            operational_status=operational_status,
            agreement=agreement,
            missing_required_models=missing_required_models,
            missing_policy_param_rules=missing_policy_param_rules,
        )

        evaluated_ids = tuple(r.rule_id for r in rule_records)
        triggered_ids = tuple(
            r.rule_id for r in rule_records if r.outcome == RuleOutcomeState.TRIGGERED
        )
        skipped_ids = tuple(
            r.rule_id for r in rule_records if r.outcome == RuleOutcomeState.SKIPPED
        )

        return QCDecisionResult(
            disposition=disposition,
            operational_status=operational_status,
            category=evidence.category,
            policy_version=policy.policy_version,
            policy_configured=policy.policy_configured,
            approval_status=policy.approval_status,
            evaluated_rule_ids=evaluated_ids,
            triggered_rule_ids=triggered_ids,
            skipped_rule_ids=skipped_ids,
            skipped_reasons=skipped_reasons,
            rule_evaluations=tuple(rule_records),
            model_agreement=agreement,
            evidence_summary=build_evidence_summary(evidence),
            reason_codes=reason_codes,
            explanation=explanation,
            warnings=warnings,
            decided_at_utc=decided_at,
            model_identities=build_model_identities(evidence),
        )
