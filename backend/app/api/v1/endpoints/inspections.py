import json
import math
from pathlib import Path
from typing import Any, List, Optional
import cv2
import httpx
import numpy as np
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from sqlalchemy import func
from sqlalchemy.orm import Session, joinedload

from app.api.deps import get_current_active_user, get_db, require_roles
from app.core.config import settings
from app.models.audit_log import DecisionAuditLog
from app.models.defect import Defect
from app.models.inspection import Inspection, InspectionDecision, InspectionStatus
from app.models.product import Product
from app.models.user import User
from app.quality.decision import evaluate_quality_decision
from app.processing import (
    PreprocessingConfig,
    assess_image_quality,
    extract_image_features,
    run_preprocessing_pipeline,
)
from app.schemas.inspection import (
    BatchAnalyzeRequest,
    BatchAnalyzeResponse,
    BatchUploadResponse,
    InspectionCreate,
    InspectionListResponse,
    InspectionOut,
    InspectionUpdate,
    PreprocessingConfigSchema,
    PreprocessResponse,
    QualityReportResponse,
    UploadErrorItem,
)
from app.services.image_validator import ImageValidationError, validate_and_read_image
from app.services.storage import BaseStorageService, get_storage_service

router = APIRouter()


def _enrich_inspection_out(
    inspection: Inspection, storage_service: BaseStorageService
) -> InspectionOut:
    """Helper to convert Inspection ORM model to InspectionOut schema with accessible image URLs."""
    out = InspectionOut.model_validate(inspection)
    out.image_url = storage_service.get_url(inspection.image_path)
    if inspection.processed_image_path:
        out.processed_image_url = storage_service.get_url(inspection.processed_image_path)
    return out


def _analyze_image_quality_safe(file_bytes: bytes) -> tuple[Optional[float], Optional[str], Optional[dict]]:
    """Helper to compute quality and features on image bytes safely."""
    try:
        nparr = np.frombuffer(file_bytes, np.uint8)
        cv_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if cv_img is not None:
            quality_res = assess_image_quality(cv_img)
            features_res = extract_image_features(cv_img)
            quality_res["features"] = features_res
            return quality_res["overall_score"], quality_res["verdict"], quality_res
    except Exception:
        pass
    return None, None, None


@router.post(
    "/upload",
    response_model=InspectionOut,
    status_code=status.HTTP_201_CREATED,
    summary="Upload single inspection image",
)
async def upload_inspection_image(
    file: UploadFile = File(..., description="Inspection image file (JPG, PNG, BMP, TIFF, WebP)"),
    product_id: int = Form(..., description="Target manufactured product ID"),
    ground_truth_label: Optional[str] = Form(None, description="Optional ground truth: normal or defective"),
    ground_truth_defect_type: Optional[str] = Form(None, description="Optional ground truth defect type"),
    db: Session = Depends(get_db),
    storage: BaseStorageService = Depends(get_storage_service),
    current_user: User = Depends(
        require_roles("quality_engineer", "supervisor", "admin")
    ),
) -> Any:
    """
    Validate, store, and create an inspection record from a single uploaded image.
    Validates file format, magic bytes, dimensions, and corruption with Pillow.
    Automatically evaluates optical quality metrics upon ingest.
    """
    # 1. Verify target product exists
    product = db.query(Product).filter(Product.id == product_id).first()
    if not product:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Product with ID {product_id} not found in catalog.",
        )

    # 2. Validate image content & dimensions
    file_bytes, meta = await validate_and_read_image(file)

    # 3. Store file through storage abstraction
    saved_path = storage.save(
        file_bytes=file_bytes,
        original_filename=meta.original_filename,
        content_type=meta.mime_type,
        subfolder=f"products/{product.sku}",
    )

    # 4. Assess optical quality & extract features
    q_score, q_verdict, q_report = _analyze_image_quality_safe(file_bytes)

    gt_label = ground_truth_label.strip().lower() if ground_truth_label else None
    gt_defect = ground_truth_defect_type.strip() if ground_truth_defect_type else None

    # 5. Create inspection database record with metadata
    inspection = Inspection(
        product_id=product.id,
        image_path=saved_path,
        original_filename=meta.original_filename,
        file_size_bytes=meta.file_size_bytes,
        image_width=meta.width,
        image_height=meta.height,
        mime_type=meta.mime_type,
        extra_metadata={
            "format": meta.format,
            "mode": meta.mode,
            "product_sku": product.sku,
            "product_name": product.name,
        },
        quality_score=q_score,
        quality_verdict=q_verdict,
        quality_report=q_report,
        ground_truth_label=gt_label,
        ground_truth_defect_type=gt_defect,
        status=InspectionStatus.PENDING.value,
        decision=None,
        overall_severity=0.0,
        created_by=current_user.id,
    )

    db.add(inspection)
    db.commit()
    db.refresh(inspection)

    return _enrich_inspection_out(inspection, storage)


@router.post(
    "/upload/batch",
    response_model=BatchUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload multiple inspection images in batch",
)
async def upload_inspection_images_batch(
    files: List[UploadFile] = File(..., description="List of image files to upload"),
    product_id: int = Form(..., description="Target manufactured product ID"),
    ground_truth_label: Optional[str] = Form(None, description="Optional default ground truth label for all files"),
    ground_truth_defect_type: Optional[str] = Form(None, description="Optional default defect type for all files"),
    labels_json: Optional[str] = Form(None, description="Optional JSON map {filename: {label, defect_type}}"),
    db: Session = Depends(get_db),
    storage: BaseStorageService = Depends(get_storage_service),
    current_user: User = Depends(
        require_roles("quality_engineer", "supervisor", "admin")
    ),
) -> Any:
    """
    Process multiple image uploads in a single batch request.
    Validates each image independently; invalid files produce detailed error reports without failing the entire batch.
    """
    product = db.query(Product).filter(Product.id == product_id).first()
    if not product:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Product with ID {product_id} not found.",
        )

    labels_map: dict[str, dict[str, Any]] = {}
    if labels_json:
        try:
            parsed = json.loads(labels_json)
            if isinstance(parsed, dict):
                labels_map = parsed
        except Exception:
            pass

    successful_inspections: List[InspectionOut] = []
    error_items: List[UploadErrorItem] = []

    for file in files:
        filename = file.filename or "unknown.jpg"
        try:
            file_bytes, meta = await validate_and_read_image(file)
            saved_path = storage.save(
                file_bytes=file_bytes,
                original_filename=meta.original_filename,
                content_type=meta.mime_type,
                subfolder=f"products/{product.sku}",
            )

            q_score, q_verdict, q_report = _analyze_image_quality_safe(file_bytes)

            per_file_gt = labels_map.get(filename) or labels_map.get(Path(filename).name) or {}
            gt_label = (per_file_gt.get("label") or ground_truth_label or "").strip().lower() or None
            gt_defect = (per_file_gt.get("defect_type") or ground_truth_defect_type or "").strip() or None

            inspection = Inspection(
                product_id=product.id,
                image_path=saved_path,
                original_filename=meta.original_filename,
                file_size_bytes=meta.file_size_bytes,
                image_width=meta.width,
                image_height=meta.height,
                mime_type=meta.mime_type,
                extra_metadata={
                    "format": meta.format,
                    "mode": meta.mode,
                    "product_sku": product.sku,
                    "product_name": product.name,
                },
                quality_score=q_score,
                quality_verdict=q_verdict,
                quality_report=q_report,
                ground_truth_label=gt_label,
                ground_truth_defect_type=gt_defect,
                status=InspectionStatus.PENDING.value,
                decision=None,
                overall_severity=0.0,
                created_by=current_user.id,
            )
            db.add(inspection)
            db.commit()
            db.refresh(inspection)

            successful_inspections.append(_enrich_inspection_out(inspection, storage))

        except ImageValidationError as ive:
            error_items.append(UploadErrorItem(filename=filename, error=ive.detail))
        except Exception as ex:
            error_items.append(UploadErrorItem(filename=filename, error=str(ex)))

    return BatchUploadResponse(
        total=len(files),
        successful=len(successful_inspections),
        failed=len(error_items),
        inspections=successful_inspections,
        errors=error_items,
    )


@router.post(
    "/{inspection_id}/preprocess",
    response_model=PreprocessResponse,
    summary="Execute image preprocessing pipeline on an inspection",
)
def preprocess_inspection_image(
    inspection_id: int,
    config_in: Optional[PreprocessingConfigSchema] = None,
    db: Session = Depends(get_db),
    storage: BaseStorageService = Depends(get_storage_service),
    current_user: User = Depends(
        require_roles("quality_engineer", "supervisor", "admin")
    ),
) -> Any:
    """
    Run the configurable OpenCV preprocessing pipeline on the inspection image.
    The original image remains untouched; the processed image is saved separately to storage.
    Updates inspection quality report and metadata.
    """
    inspection = (
        db.query(Inspection)
        .options(joinedload(Inspection.product))
        .filter(Inspection.id == inspection_id)
        .first()
    )
    if not inspection:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Inspection record not found.",
        )

    # 1. Load original image bytes from storage
    try:
        raw_bytes = storage.get(inspection.image_path)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to read image from storage: {str(e)}",
        )

    nparr = np.frombuffer(raw_bytes, np.uint8)
    cv_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if cv_img is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not decode image for preprocessing.",
        )

    # 2. Build pipeline config
    pipeline_config = PreprocessingConfig(**(config_in.model_dump() if config_in else {}))

    # 3. Run preprocessing pipeline
    processed_img, pipeline_metadata = run_preprocessing_pipeline(cv_img, pipeline_config)

    # 4. Save processed image separately (original is never modified)
    sku = inspection.product.sku if inspection.product else "default"
    success, encoded_png = cv2.imencode(".png", processed_img)
    if not success:
        raise HTTPException(status_code=500, detail="Failed to encode processed image.")

    orig_stem = Path(inspection.original_filename or f"insp_{inspection.id}").stem
    processed_path = storage.save(
        file_bytes=encoded_png.tobytes(),
        original_filename=f"proc_{orig_stem}.png",
        content_type="image/png",
        subfolder=f"products/{sku}/processed",
    )

    # 5. Evaluate quality & extract features on the processed result
    quality_res = assess_image_quality(processed_img)
    features_res = extract_image_features(processed_img)
    quality_res["features"] = features_res

    # 6. Update database record
    inspection.processed_image_path = processed_path
    inspection.quality_score = quality_res["overall_score"]
    inspection.quality_verdict = quality_res["verdict"]
    inspection.quality_report = quality_res
    inspection.preprocessing_config = pipeline_metadata["config"]
    db.commit()
    db.refresh(inspection)

    return PreprocessResponse(
        inspection_id=inspection.id,
        message="Preprocessing pipeline executed successfully.",
        processed_image_url=storage.get_url(processed_path),
        processed_image_path=processed_path,
        quality_verdict=quality_res["verdict"],
        quality_score=quality_res["overall_score"],
        pipeline_metadata=pipeline_metadata,
        quality_report=quality_res,
    )


@router.get(
    "/{inspection_id}/quality-report",
    response_model=QualityReportResponse,
    summary="Get optical image quality analysis and verdict for an inspection",
)
def get_inspection_quality_report(
    inspection_id: int,
    db: Session = Depends(get_db),
    storage: BaseStorageService = Depends(get_storage_service),
    current_user: User = Depends(
        require_roles("quality_engineer", "supervisor", "admin")
    ),
) -> Any:
    """Retrieve full optical quality analysis report, metrics breakdown, and feature descriptors."""
    inspection = db.query(Inspection).filter(Inspection.id == inspection_id).first()
    if not inspection:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Inspection record not found.",
        )

    report = inspection.quality_report
    if not report or "metrics_breakdown" not in report:
        # Compute dynamically if missing
        try:
            target_path = inspection.processed_image_path or inspection.image_path
            raw_bytes = storage.get(target_path)
            nparr = np.frombuffer(raw_bytes, np.uint8)
            cv_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if cv_img is not None:
                report = assess_image_quality(cv_img)
                features_res = extract_image_features(cv_img)
                report["features"] = features_res
                inspection.quality_score = report["overall_score"]
                inspection.quality_verdict = report["verdict"]
                inspection.quality_report = report
                db.commit()
                db.refresh(inspection)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to generate quality report: {e}")

    original_url = storage.get_url(inspection.image_path)
    processed_url = storage.get_url(inspection.processed_image_path) if inspection.processed_image_path else None

    return QualityReportResponse(
        inspection_id=inspection.id,
        verdict=report.get("verdict", "pass"),
        overall_score=report.get("overall_score", 80.0),
        reasons=report.get("reasons", []),
        resolution=report.get("resolution", {
            "width": inspection.image_width or 0,
            "height": inspection.image_height or 0,
            "megapixels": round(((inspection.image_width or 0) * (inspection.image_height or 0)) / 1_000_000.0, 3),
            "aspect_ratio": round(float(inspection.image_width or 1) / float(inspection.image_height or 1), 3),
        }),
        blur_score=report.get("blur_score", 0.0),
        brightness=report.get("brightness", 0.0),
        contrast=report.get("contrast", 0.0),
        noise_estimate=report.get("noise_estimate", 0.0),
        metrics_breakdown=report.get("metrics_breakdown", {}),
        features=report.get("features", {}),
        original_image_url=original_url,
        processed_image_url=processed_url,
    )


@router.get("", response_model=InspectionListResponse, summary="List inspections with pagination and filters")
def list_inspections(
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(15, ge=1, le=100, description="Items per page"),
    status_filter: Optional[str] = Query(None, alias="status"),
    decision_filter: Optional[str] = Query(None, alias="decision"),
    quality_filter: Optional[str] = Query(None, alias="quality_verdict"),
    product_id: Optional[int] = Query(None, description="Filter by product ID"),
    search: Optional[str] = Query(None, description="Filter by filename or image path"),
    db: Session = Depends(get_db),
    storage: BaseStorageService = Depends(get_storage_service),
    current_user: User = Depends(
        require_roles("quality_engineer", "supervisor", "admin")
    ),
) -> Any:
    """Retrieve paginated inspection records with filters."""
    query = (
        db.query(Inspection)
        .options(joinedload(Inspection.defects), joinedload(Inspection.reports))
    )

    if status_filter:
        query = query.filter(Inspection.status == status_filter)
    if decision_filter:
        query = query.filter(Inspection.decision == decision_filter)
    if quality_filter:
        query = query.filter(Inspection.quality_verdict == quality_filter)
    if product_id:
        query = query.filter(Inspection.product_id == product_id)
    if search:
        search_pattern = f"%{search.strip()}%"
        query = query.filter(
            (Inspection.original_filename.ilike(search_pattern))
            | (Inspection.image_path.ilike(search_pattern))
        )

    total = query.count()
    offset = (page - 1) * page_size
    inspections = query.order_by(Inspection.created_at.desc()).offset(offset).limit(page_size).all()
    total_pages = math.ceil(total / page_size) if total > 0 else 1

    items = [_enrich_inspection_out(insp, storage) for insp in inspections]

    return InspectionListResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


@router.get("/{inspection_id}", response_model=InspectionOut, summary="Get inspection details")
def get_inspection(
    inspection_id: int,
    db: Session = Depends(get_db),
    storage: BaseStorageService = Depends(get_storage_service),
    current_user: User = Depends(
        require_roles("quality_engineer", "supervisor", "admin")
    ),
) -> Any:
    """Retrieve full details of an inspection including defect analysis and image URL."""
    inspection = (
        db.query(Inspection)
        .options(joinedload(Inspection.defects), joinedload(Inspection.reports))
        .filter(Inspection.id == inspection_id)
        .first()
    )
    if not inspection:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Inspection record not found.",
        )
    return _enrich_inspection_out(inspection, storage)


@router.delete(
    "/{inspection_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete an inspection and its stored image",
)
def delete_inspection(
    inspection_id: int,
    db: Session = Depends(get_db),
    storage: BaseStorageService = Depends(get_storage_service),
    current_user: User = Depends(
        require_roles("supervisor", "admin", "quality_engineer")
    ),
) -> Any:
    """
    Delete an inspection record and remove its original and processed image files from storage.
    Quality engineers can delete their own queued inspections; Supervisors and Admins can delete any.
    """
    inspection = db.query(Inspection).filter(Inspection.id == inspection_id).first()
    if not inspection:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Inspection record not found.",
        )

    # Non-admins and non-supervisors can only delete inspections they created
    if current_user.role == "quality_engineer" and inspection.created_by != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Quality Engineers can only delete inspections they created.",
        )

    # Delete physical image files (both original and processed if present)
    if inspection.image_path:
        storage.delete(inspection.image_path)
    if inspection.processed_image_path:
        storage.delete(inspection.processed_image_path)

    db.delete(inspection)
    db.commit()

    return {
        "message": f"Inspection #{inspection_id} successfully deleted.",
        "id": inspection_id,
    }


async def _run_ml_analysis_for_inspection(
    inspection: Inspection,
    db: Session,
    storage: BaseStorageService,
) -> Inspection:
    """Call external ML inference service over HTTP and persist results + Defect rows."""
    raw_bytes = storage.get(inspection.image_path)
    filename = inspection.original_filename or f"insp_{inspection.id}.png"
    mime = inspection.mime_type or "image/png"
    base_url = settings.ML_INFERENCE_URL.rstrip("/")

    try:
        async with httpx.AsyncClient(timeout=settings.ML_INFERENCE_TIMEOUT_S) as client:
            resp = await client.post(
                f"{base_url}/predict",
                files={"file": (filename, raw_bytes, mime)},
            )
            if resp.status_code >= 400:
                detail = resp.json().get("detail", resp.text) if resp.text else f"HTTP {resp.status_code}"
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"ML inference service error: {detail}",
                )
            ml_data = resp.json()

            # Fetch and persist overlay images into backend storage so /uploads/... serves them directly
            sku = inspection.product.sku if inspection.product else "default"
            orig_stem = Path(filename).stem
            overlays_in = ml_data.get("overlays", {})
            saved_overlays: dict[str, Optional[str]] = {}
            for key_url, key_path, suffix in [
                ("unet_mask_url", "unet_mask_path", "unet_mask"),
                ("patchcore_heatmap_url", "patchcore_heatmap_path", "patchcore_heatmap"),
                ("combined_url", "combined_path", "combined"),
            ]:
                rel_u = overlays_in.get(key_url)
                if rel_u:
                    ov_resp = await client.get(f"{base_url}{rel_u}")
                    if ov_resp.status_code == 200:
                        stored_p = storage.save(
                            file_bytes=ov_resp.content,
                            original_filename=f"insp_{inspection.id}_{orig_stem}_{suffix}.png",
                            content_type="image/png",
                            subfolder=f"products/{sku}/overlays",
                        )
                        saved_overlays[key_path] = stored_p
                        saved_overlays[key_url] = storage.get_url(stored_p)
    except HTTPException:
        raise
    except (httpx.ConnectError, httpx.TimeoutException) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"ML inference service unavailable at {base_url}: {exc}",
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to communicate with ML inference service: {exc}",
        )

    # Phase 6: Run YAML-configurable severity scoring & quality decision engine
    q_result = evaluate_quality_decision(
        ml_data=ml_data,
        defect_type_label=inspection.ground_truth_defect_type,
    )
    final_dec = str(q_result.get("final_decision", "REVIEW")).upper()
    if final_dec == "PASS":
        db_decision = InspectionDecision.PASS.value
    elif final_dec == "REJECT":
        db_decision = InspectionDecision.FAIL.value
    elif final_dec == "REWORK":
        db_decision = InspectionDecision.REWORK.value
    else:
        db_decision = InspectionDecision.MANUAL_REVIEW.value

    overall_sev = float(q_result.get("severity_score", 0.0))

    # Clear prior Defect rows if re-analyzing
    db.query(Defect).filter(Defect.inspection_id == inspection.id).delete()

    unet_ov_path = saved_overlays.get("unet_mask_path") or ml_data.get("overlays", {}).get("unet_mask_path")
    pc_ov_path = saved_overlays.get("patchcore_heatmap_path") or ml_data.get("overlays", {}).get("patchcore_heatmap_path")
    scored_components = q_result.get("components", [])
    resolved_dtype = str(q_result.get("resolved_defect_type", "bottle_anomaly"))

    for comp in scored_components:
        sub = comp.get("sub_scores", {})
        c_conf = float(comp.get("max_prob") or ml_data.get("unet_max_prob") or 0.0)
        is_fallback = comp.get("area_px", 0) == 0 and str(comp.get("dominant_zone", "")).endswith("(fallback)")
        db.add(Defect(
            inspection_id=inspection.id,
            defect_type="patchcore_anomaly" if is_fallback else resolved_dtype,
            confidence=min(1.0, max(0.0, c_conf if not is_fallback else 0.9)),
            bounding_box=comp.get("bounding_box"),
            segmentation_mask_path=pc_ov_path if is_fallback else unet_ov_path,
            size_score=float(sub.get("size") or 0.0),
            location_score=float(sub.get("location") or 0.0),
            defect_type_score=float(sub.get("defect_type") or 0.0),
            confidence_score=float(sub.get("confidence")) if sub.get("confidence") is not None else None,
            severity_score=float(comp.get("severity_score") or 0.0),
            area_px=comp.get("area_px"),
            area_percent=comp.get("area_percent"),
            centroid=comp.get("centroid"),
            is_border_touching=bool(comp.get("border_touching", False)),
            severity_mode=q_result.get("severity_mode"),
            severity_level=comp.get("severity_level"),
        ))

    prev_decision = inspection.decision
    inspection.status = InspectionStatus.COMPLETED.value
    inspection.decision = db_decision
    inspection.overall_severity = overall_sev
    inspection.severity_level = q_result.get("severity_level")
    inspection.severity_mode = q_result.get("severity_mode")
    inspection.decision_config_version = q_result.get("config_version")
    inspection.quality_decision = q_result
    inspection.ml_analysis = {
        "decision_raw": str(ml_data.get("decision", "REVIEW")).upper(),
        "patchcore_score": ml_data.get("patchcore_score"),
        "patchcore_threshold": ml_data.get("patchcore_threshold"),
        "patchcore_flag": ml_data.get("patchcore_flag"),
        "unet_max_prob": ml_data.get("unet_max_prob"),
        "unet_threshold": ml_data.get("unet_threshold"),
        "unet_flag": ml_data.get("unet_flag"),
        "mask_area_px": ml_data.get("mask_area_px"),
        "mask_area_percent": ml_data.get("mask_area_percent"),
        "bounding_box": ml_data.get("bounding_box"),
        "centroid": ml_data.get("centroid"),
        "connected_component_count": ml_data.get("connected_component_count"),
        "out_of_domain": ml_data.get("out_of_domain"),
        "out_of_domain_warning": ml_data.get("out_of_domain_warning"),
        "model_scope": ml_data.get("model_scope"),
        "model_versions": ml_data.get("model_versions"),
        "inference_time_ms": ml_data.get("inference_time_ms"),
        "overlays": saved_overlays,
    }
    db.flush()

    db.add(DecisionAuditLog(
        inspection_id=inspection.id,
        action="auto_decision",
        previous_decision=prev_decision,
        new_decision=final_dec,
        severity_score=overall_sev,
        severity_level=q_result.get("severity_level"),
        severity_mode=q_result.get("severity_mode"),
        config_version=q_result.get("config_version"),
        actor_type="system",
        actor_user_id=None,
        actor_role="system",
        comment="; ".join(q_result.get("reasons", [])[:3]),
        inputs_snapshot={
            "patchcore_score": ml_data.get("patchcore_score"),
            "patchcore_flag": ml_data.get("patchcore_flag"),
            "unet_max_prob": ml_data.get("unet_max_prob"),
            "unet_flag": ml_data.get("unet_flag"),
            "mask_area_px": ml_data.get("mask_area_px"),
            "mask_area_percent": ml_data.get("mask_area_percent"),
            "out_of_domain": ml_data.get("out_of_domain"),
            "ground_truth_defect_type": inspection.ground_truth_defect_type,
        },
        outputs_snapshot=q_result,
    ))
    db.commit()
    db.refresh(inspection)
    return inspection


@router.post(
    "/{inspection_id}/analyze",
    response_model=InspectionOut,
    summary="Run AI defect detection & segmentation analysis on an inspection",
)
async def analyze_inspection(
    inspection_id: int,
    db: Session = Depends(get_db),
    storage: BaseStorageService = Depends(get_storage_service),
    current_user: User = Depends(
        require_roles("quality_engineer", "supervisor", "admin")
    ),
) -> Any:
    inspection = (
        db.query(Inspection)
        .options(joinedload(Inspection.product), joinedload(Inspection.defects), joinedload(Inspection.reports))
        .filter(Inspection.id == inspection_id)
        .first()
    )
    if not inspection:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Inspection record not found.",
        )

    inspection = await _run_ml_analysis_for_inspection(inspection, db, storage)
    return _enrich_inspection_out(inspection, storage)


@router.post(
    "/analyze/batch",
    response_model=BatchAnalyzeResponse,
    summary="Run AI defect analysis on multiple inspections",
)
async def analyze_inspections_batch(
    payload: BatchAnalyzeRequest,
    db: Session = Depends(get_db),
    storage: BaseStorageService = Depends(get_storage_service),
    current_user: User = Depends(
        require_roles("quality_engineer", "supervisor", "admin")
    ),
) -> Any:
    completed: List[InspectionOut] = []
    errors: List[UploadErrorItem] = []

    for insp_id in payload.inspection_ids:
        inspection = (
            db.query(Inspection)
            .options(joinedload(Inspection.product), joinedload(Inspection.defects), joinedload(Inspection.reports))
            .filter(Inspection.id == insp_id)
            .first()
        )
        if not inspection:
            errors.append(UploadErrorItem(filename=f"inspection_{insp_id}", error="Inspection not found"))
            continue
        try:
            updated = await _run_ml_analysis_for_inspection(inspection, db, storage)
            completed.append(_enrich_inspection_out(updated, storage))
        except HTTPException as he:
            errors.append(UploadErrorItem(filename=inspection.original_filename or f"inspection_{insp_id}", error=str(he.detail)))
        except Exception as ex:
            errors.append(UploadErrorItem(filename=inspection.original_filename or f"inspection_{insp_id}", error=str(ex)))

    return BatchAnalyzeResponse(
        total=len(payload.inspection_ids),
        completed=len(completed),
        failed=len(errors),
        inspections=completed,
        errors=errors,
    )
