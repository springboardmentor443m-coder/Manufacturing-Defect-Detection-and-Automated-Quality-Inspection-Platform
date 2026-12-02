from datetime import datetime, timezone
from typing import Any, List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session, joinedload
import yaml

from app.api.deps import get_current_active_user, get_db, require_roles
from app.api.v1.endpoints.inspections import _enrich_inspection_out
from app.models.audit_log import DecisionAuditLog
from app.models.inspection import Inspection, InspectionDecision
from app.models.user import User
from app.quality.decision import (
    CONFIG_PATH,
    load_decision_config,
    save_decision_config,
    validate_decision_config,
)
from app.schemas.inspection import (
    AuditLogOut,
    DecisionConfigOut,
    DecisionConfigUpdateRequest,
    InspectionOut,
    ReviewActionRequest,
    ReviewQueueResponse,
)
from app.services.storage import BaseStorageService, get_storage_service

router = APIRouter()


@router.get(
    "/review-queue",
    response_model=ReviewQueueResponse,
    summary="List inspections currently requiring manual review",
)
def get_review_queue(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
    storage: BaseStorageService = Depends(get_storage_service),
    current_user: User = Depends(get_current_active_user),
) -> Any:
    base_q = (
        db.query(Inspection)
        .options(
            joinedload(Inspection.product),
            joinedload(Inspection.defects),
            joinedload(Inspection.reports),
        )
        .filter(Inspection.decision == InspectionDecision.MANUAL_REVIEW.value)
        .order_by(Inspection.updated_at.desc())
    )
    total = db.query(Inspection).filter(Inspection.decision == InspectionDecision.MANUAL_REVIEW.value).count()
    items = base_q.offset(skip).limit(limit).all()
    return ReviewQueueResponse(
        total=total,
        items=[_enrich_inspection_out(item, storage) for item in items],
    )


@router.post(
    "/inspections/{inspection_id}/review",
    response_model=InspectionOut,
    summary="Confirm, override, or resolve an inspection decision with mandatory comment",
)
def submit_manual_review(
    inspection_id: int,
    payload: ReviewActionRequest,
    db: Session = Depends(get_db),
    storage: BaseStorageService = Depends(get_storage_service),
    current_user: User = Depends(
        require_roles("quality_engineer", "supervisor", "admin")
    ),
) -> Any:
    role_val = current_user.role.value if hasattr(current_user.role, "value") else str(current_user.role)
    if payload.action == "resolve" and role_val not in ("supervisor", "admin"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only supervisor or admin roles can resolve disagreements.",
        )

    inspection = (
        db.query(Inspection)
        .options(
            joinedload(Inspection.product),
            joinedload(Inspection.defects),
            joinedload(Inspection.reports),
        )
        .filter(Inspection.id == inspection_id)
        .first()
    )
    if not inspection:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Inspection not found.")

    dec_upper = payload.decision.upper()
    if dec_upper == "PASS":
        new_db_decision = InspectionDecision.PASS.value
    elif dec_upper == "REJECT":
        new_db_decision = InspectionDecision.FAIL.value
    elif dec_upper == "REWORK":
        new_db_decision = InspectionDecision.REWORK.value
    else:
        new_db_decision = InspectionDecision.MANUAL_REVIEW.value

    prev_qd = dict(inspection.quality_decision or {})
    prev_final = str(prev_qd.get("final_decision") or inspection.decision or "REVIEW").upper()

    review_record = {
        "action": payload.action,
        "previous_decision": prev_final,
        "new_decision": dec_upper,
        "comment": payload.comment,
        "reviewer_id": current_user.id,
        "reviewer_email": current_user.email,
        "reviewer_role": role_val,
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
    }

    reasons = list(prev_qd.get("reasons") or [])
    reasons.append(f"[{payload.action.upper()} by {role_val}] -> {dec_upper}: {payload.comment}")

    updated_qd = {
        **prev_qd,
        "final_decision": dec_upper,
        "reasons": reasons,
        "manual_review": review_record,
    }

    inspection.decision = new_db_decision
    inspection.quality_decision = updated_qd
    db.flush()

    cfg = load_decision_config()
    db.add(
        DecisionAuditLog(
            inspection_id=inspection.id,
            action=payload.action,
            previous_decision=prev_final,
            new_decision=dec_upper,
            severity_score=inspection.overall_severity,
            severity_level=inspection.severity_level,
            severity_mode=inspection.severity_mode or str(cfg.get("severity_mode", "guide_mode")),
            config_version=inspection.decision_config_version or str(cfg.get("config_version", "1.0.0")),
            actor_type="user",
            actor_user_id=current_user.id,
            actor_role=role_val,
            comment=payload.comment,
            inputs_snapshot={"previous_quality_decision": prev_qd},
            outputs_snapshot={"manual_review": review_record, "final_decision": dec_upper},
        )
    )
    db.commit()
    db.refresh(inspection)
    return _enrich_inspection_out(inspection, storage)


@router.get(
    "/inspections/{inspection_id}/audit-logs",
    response_model=List[AuditLogOut],
    summary="List full decision audit history for an inspection",
)
def get_inspection_audit_logs(
    inspection_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> Any:
    exists = db.query(Inspection.id).filter(Inspection.id == inspection_id).first()
    if not exists:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Inspection not found.")
    return (
        db.query(DecisionAuditLog)
        .filter(DecisionAuditLog.inspection_id == inspection_id)
        .order_by(DecisionAuditLog.created_at.desc(), DecisionAuditLog.id.desc())
        .all()
    )


@router.get(
    "/config",
    response_model=DecisionConfigOut,
    summary="View the active YAML quality decision engine configuration",
)
def get_decision_config(
    current_user: User = Depends(get_current_active_user),
) -> Any:
    cfg = load_decision_config()
    yaml_text = CONFIG_PATH.read_text(encoding="utf-8")
    return DecisionConfigOut(config=cfg, yaml_text=yaml_text)


@router.put(
    "/config",
    response_model=DecisionConfigOut,
    summary="Validate and update the YAML quality decision engine configuration (Admin only)",
)
def update_decision_config(
    payload: DecisionConfigUpdateRequest,
    current_user: User = Depends(require_roles("admin")),
) -> Any:
    if payload.yaml_text is not None:
        try:
            parsed = yaml.safe_load(payload.yaml_text)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid YAML syntax: {exc}",
            )
    elif payload.config is not None:
        parsed = payload.config
    else:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Provide either 'config' object or 'yaml_text'.",
        )

    if not isinstance(parsed, dict):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Configuration root must be a YAML mapping/object.",
        )

    try:
        validate_decision_config(parsed)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Configuration validation failed: {exc}",
        )

    save_decision_config(parsed)
    saved_text = CONFIG_PATH.read_text(encoding="utf-8")
    return DecisionConfigOut(config=parsed, yaml_text=saved_text)
