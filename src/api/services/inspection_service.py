"""VisionInspect AI — Synchronous Inspection Orchestration Service."""

from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from fastapi import UploadFile, status
from PIL import Image, UnidentifiedImageError

from src.api.exceptions import (
    InferenceTimeoutAPIError,
    InvalidUploadAPIError,
    PayloadTooLargeAPIError,
)
from src.api.middleware import get_request_id
from src.api.schemas.inspection import (
    ArtifactLinkSchema,
    InspectionResponse,
    ModelExecutionSummarySchema,
    QCDecisionSummarySchema,
)
from src.api.worker_manager import InFlightRequestTracker, InferenceWorkerManager
from src.core.config import Settings
from src.database.base import utc_now
from src.database.exceptions import DatabaseNotConfiguredError
from src.database.models import (
    ArtifactMetadataORM,
    InspectionORM,
    ModelExecutionORM,
    QCDecisionORM,
)
from src.database.unit_of_work import AsyncUnitOfWork
from src.inference.base import UnsupportedCategoryError, UnsupportedModelTypeError
from src.inference.dispatcher import (
    SUPPORTED_DISPATCH_MODES,
    DispatchResult,
    InferenceDispatcher,
)
from src.inference.registry import ModelRegistry
from src.postprocessing import (
    DefectPostProcessor,
    InspectionVisualizer,
    MaskPostProcessResult,
    prepare_patchcore_display_heatmap,
)
from src.quality import QCDecisionEngine, QCDecisionResult, evidence_from_phase5b, load_qc_policy
from src.storage import ArtifactStore, ArtifactType

logger = logging.getLogger("visioninspect.api.inspection_service")

ALLOWED_UPLOAD_CONTENT_TYPES = frozenset({"image/png", "image/jpeg", "image/jpg"})
ALLOWED_DECODED_IMAGE_FORMATS = frozenset({"PNG", "JPEG"})
_MIN_IMAGE_DIM = 16
_MAX_IMAGE_DIM = 4096
_READ_CHUNK_SIZE = 65536


def _sanitize_display_filename(raw_filename: Optional[str]) -> Optional[str]:
    if not raw_filename:
        return None
    cleaned = raw_filename.replace("\x00", "").replace("\\", "/")
    base = Path(cleaned).name.strip()
    if not base:
        return None
    return base[:255]


def orm_to_inspection_response(inspection: InspectionORM) -> InspectionResponse:
    """Translates eagerly loaded InspectionORM graph into explicit API response DTO."""
    executions = [
        ModelExecutionSummarySchema(
            id=me.id,
            model_type=me.model_type,  # type: ignore[arg-type]
            execution_status=me.execution_status,  # type: ignore[arg-type]
            score_space=me.score_space,
            raw_anomaly_score=me.raw_anomaly_score,
            calibrated_threshold=me.calibrated_threshold,
            is_anomaly=me.is_anomaly,
            has_defect_pixels=me.has_defect_pixels,
            component_count=me.component_count,
            predicted_defect_pixels=me.predicted_defect_pixels,
            predicted_defect_area_pct=me.predicted_defect_area_pct,
            max_probability=me.max_probability,
            mean_probability=me.mean_probability,
            components_summary=me.components_summary,
            artifact_sha256=me.artifact_sha256,
            model_protocol=me.model_protocol,
            calibration_protocol=me.calibration_protocol,
            duration_ms=me.duration_ms,
            error_code=me.error_code,
            error_message=me.error_message,
        )
        for me in sorted(inspection.model_executions, key=lambda x: x.model_type)
    ]

    latest_qc: Optional[QCDecisionSummarySchema] = None
    if inspection.qc_decisions:
        ordered_qc = sorted(
            inspection.qc_decisions, key=lambda d: d.decided_at, reverse=True
        )
        top = ordered_qc[0]
        latest_qc = QCDecisionSummarySchema(
            id=top.id,
            disposition=top.disposition,  # type: ignore[arg-type]
            operational_status=top.operational_status,
            model_agreement=top.model_agreement,
            policy_version=top.policy_version,
            policy_configured=top.policy_configured,
            approval_status=top.approval_status,
            reason_codes=list(top.reason_codes),
            evaluated_rule_ids=list(top.evaluated_rule_ids),
            triggered_rule_ids=list(top.triggered_rule_ids),
            skipped_rule_ids=list(top.skipped_rule_ids),
            explanation=top.explanation,
            warnings=list(top.warnings),
            decided_at=top.decided_at,
        )

    artifacts = [
        ArtifactLinkSchema(
            id=art.id,
            artifact_type=art.artifact_type,
            content_type=art.content_type,
            size_bytes=art.size_bytes,
            sha256=art.sha256,
            created_at=art.created_at,
            download_url=f"/inspections/{inspection.id}/overlay?artifact_type={art.artifact_type}",
        )
        for art in sorted(inspection.artifacts, key=lambda a: a.artifact_type)
    ]

    return InspectionResponse(
        inspection_id=inspection.id,
        category=inspection.category,
        model_mode=inspection.execution_mode,  # type: ignore[arg-type]
        lifecycle_status=inspection.lifecycle_status,
        created_at=inspection.created_at,
        completed_at=inspection.completed_at,
        original_filename=inspection.original_filename,
        original_content_type=inspection.original_content_type,
        original_size_bytes=inspection.original_size_bytes,
        original_image_sha256=inspection.original_image_sha256,
        image_width=inspection.image_width,
        image_height=inspection.image_height,
        processed_width=inspection.processed_width,
        processed_height=inspection.processed_height,
        total_duration_ms=inspection.total_duration_ms,
        error_summary=inspection.error_summary,
        model_executions=executions,
        qc_decision=latest_qc,
        artifacts=artifacts,
    )


class InspectionApplicationService:
    """Orchestrates upload validation, bounded inference, QC, persistence, and retrieval."""

    def __init__(
        self,
        *,
        settings: Settings,
        registry: ModelRegistry,
        dispatcher: InferenceDispatcher,
        postprocessor: DefectPostProcessor,
        visualizer: InspectionVisualizer,
        qc_engine: QCDecisionEngine,
        artifact_store: ArtifactStore,
        session_factory: Optional[Callable[[], Any]],
        worker_manager: InferenceWorkerManager,
        request_tracker: Optional[InFlightRequestTracker] = None,
    ) -> None:
        self._settings = settings
        self._registry = registry
        self._dispatcher = dispatcher
        self._postprocessor = postprocessor
        self._visualizer = visualizer
        self._qc_engine = qc_engine
        self._artifact_store = artifact_store
        self._session_factory = session_factory
        self._worker_manager = worker_manager
        self._request_tracker = request_tracker or InFlightRequestTracker()

    def _require_session_factory(self) -> Callable[[], Any]:
        if self._session_factory is None:
            raise DatabaseNotConfiguredError(
                "DATABASE_URL is not configured; persistence is unavailable."
            )
        return self._session_factory

    def _validate_category_and_mode(
        self, category: str, model_mode: str
    ) -> Tuple[str, str]:
        approved = self._registry.list_categories()
        norm_cat = category.strip().lower() if isinstance(category, str) else ""
        if norm_cat not in approved:
            raise UnsupportedCategoryError(
                f"Unsupported category '{category}'. Supported categories: {approved}."
            )
        norm_mode = model_mode.strip().lower() if isinstance(model_mode, str) else ""
        if norm_mode not in SUPPORTED_DISPATCH_MODES:
            raise UnsupportedModelTypeError(
                f"Unsupported model_mode '{model_mode}'. Supported modes: {SUPPORTED_DISPATCH_MODES}."
            )
        # Verify required category artifacts before committing work
        self._registry.verify_category(norm_cat)
        return norm_cat, norm_mode

    async def _read_upload_bounded(self, image_file: Optional[UploadFile]) -> bytes:
        if image_file is None:
            raise InvalidUploadAPIError(
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="ERR_MISSING_UPLOAD",
                message="Image file field 'image' is required.",
            )

        if image_file.content_type:
            ct = image_file.content_type.split(";", 1)[0].strip().lower()
            if ct and ct not in ALLOWED_UPLOAD_CONTENT_TYPES:
                raise InvalidUploadAPIError(
                    status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                    error_code="ERR_INVALID_IMAGE_FORMAT",
                    message=f"Unsupported content type '{ct}'. Only PNG and JPEG images are accepted.",
                )

        max_bytes = self._settings.max_upload_size_bytes
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = await image_file.read(_READ_CHUNK_SIZE)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise PayloadTooLargeAPIError(self._settings.MAX_UPLOAD_SIZE_MB)
            chunks.append(chunk)

        if total == 0:
            raise InvalidUploadAPIError(
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="ERR_EMPTY_UPLOAD",
                message="Uploaded image file is empty.",
            )
        return b"".join(chunks)

    def _decode_and_validate_image(
        self, raw_bytes: bytes
    ) -> Tuple[str, int, int]:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img_probe:
                img_format = (img_probe.format or "").upper()
                img_probe.verify()
        except UnidentifiedImageError as exc:
            raise InvalidUploadAPIError(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                error_code="ERR_CORRUPT_IMAGE",
                message="Uploaded file is not a recognizable image.",
            ) from exc
        except Exception as exc:
            raise InvalidUploadAPIError(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                error_code="ERR_CORRUPT_IMAGE",
                message="Uploaded image failed header verification.",
            ) from exc

        if img_format not in ALLOWED_DECODED_IMAGE_FORMATS:
            raise InvalidUploadAPIError(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                error_code="ERR_INVALID_IMAGE_FORMAT",
                message=f"Unsupported image encoding '{img_format}'. Only PNG and JPEG are allowed.",
            )

        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                img.load()
                width, height = img.size
        except Exception as exc:
            raise InvalidUploadAPIError(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                error_code="ERR_CORRUPT_IMAGE",
                message="Uploaded image pixel data is truncated or corrupted.",
            ) from exc

        if (
            width < _MIN_IMAGE_DIM
            or height < _MIN_IMAGE_DIM
            or width > _MAX_IMAGE_DIM
            or height > _MAX_IMAGE_DIM
        ):
            raise InvalidUploadAPIError(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                error_code="ERR_INVALID_DIMENSIONS",
                message=f"Image dimensions ({width}x{height}) must lie within [{_MIN_IMAGE_DIM}, {_MAX_IMAGE_DIM}].",
            )

        canonical_ct = "image/png" if img_format == "PNG" else "image/jpeg"
        return canonical_ct, int(width), int(height)

    async def _mark_inspection_failed(
        self,
        session_factory: Callable[[], Any],
        inspection_id: uuid.UUID,
        error_summary: str,
    ) -> None:
        try:
            async with AsyncUnitOfWork(session_factory) as uow:
                insp = await uow.inspections.get_by_id(inspection_id)
                if insp is not None and insp.lifecycle_status in ("PENDING", "PROCESSING"):
                    insp.lifecycle_status = "FAILED"
                    insp.completed_at = utc_now()
                    insp.error_summary = error_summary
        except Exception as exc:
            logger.error(
                "Failed to update inspection=%s lifecycle_status=FAILED (request_id=%s): %s",
                inspection_id,
                get_request_id(),
                type(exc).__name__,
            )

    def _safe_cleanup_keys(self, keys: List[str], inspection_id: uuid.UUID) -> None:
        if not keys:
            return
        try:
            self._artifact_store.cleanup_created(keys)
        except Exception as exc:
            logger.error(
                "Cleanup failed for inspection=%s request_id=%s key_count=%d: %s",
                inspection_id,
                get_request_id(),
                len(keys),
                type(exc).__name__,
            )

    async def create_inspection(
        self,
        *,
        image_file: Optional[UploadFile],
        category: str,
        model_mode: str,
    ) -> InspectionResponse:
        norm_cat, norm_mode = self._validate_category_and_mode(category, model_mode)
        raw_bytes = await self._read_upload_bounded(image_file)
        content_type, img_w, img_h = self._decode_and_validate_image(raw_bytes)
        image_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        display_filename = _sanitize_display_filename(
            image_file.filename if image_file is not None else None
        )

        session_factory = self._require_session_factory()
        async with self._request_tracker.track():
            return await self._execute_create_inspection(
                session_factory=session_factory,
                raw_bytes=raw_bytes,
                norm_cat=norm_cat,
                norm_mode=norm_mode,
                content_type=content_type,
                img_w=img_w,
                img_h=img_h,
                image_sha256=image_sha256,
                display_filename=display_filename,
            )

    async def _execute_create_inspection(
        self,
        *,
        session_factory: Callable[[], Any],
        raw_bytes: bytes,
        norm_cat: str,
        norm_mode: str,
        content_type: str,
        img_w: int,
        img_h: int,
        image_sha256: str,
        display_filename: Optional[str],
    ) -> InspectionResponse:
        inspection_id = uuid.uuid4()
        original_keys: List[str] = []

        # Store original upload first; remove only if initial DB creation fails
        stored_orig = self._artifact_store.store_bytes(
            inspection_id=inspection_id,
            artifact_type=ArtifactType.ORIGINAL_IMAGE,
            data=raw_bytes,
            content_type=content_type,
        )
        original_keys.append(stored_orig.storage_key)

        try:
            async with AsyncUnitOfWork(session_factory) as uow:
                await uow.inspections.create(
                    InspectionORM(
                        id=inspection_id,
                        category=norm_cat,
                        execution_mode=norm_mode,
                        lifecycle_status="PROCESSING",
                        created_at=utc_now(),
                        original_filename=display_filename,
                        original_content_type=content_type,
                        original_size_bytes=len(raw_bytes),
                        original_image_sha256=image_sha256,
                        image_width=img_w,
                        image_height=img_h,
                    )
                )
                await uow.artifacts.register(
                    ArtifactMetadataORM(
                        inspection_id=inspection_id,
                        artifact_type=ArtifactType.ORIGINAL_IMAGE.value,
                        storage_key=stored_orig.storage_key,
                        content_type=stored_orig.content_type,
                        size_bytes=stored_orig.size_bytes,
                        sha256=stored_orig.sha256,
                        created_at=stored_orig.created_at,
                    )
                )
        except Exception:
            self._safe_cleanup_keys(original_keys, inspection_id)
            raise

        # Bounded synchronous inference inside isolated worker pool with strict permit ownership
        try:
            dispatch_res: DispatchResult = await self._worker_manager.submit_and_wait(
                self._dispatcher.dispatch,
                raw_bytes,
                norm_cat,
                timeout_sec=self._settings.INFERENCE_TIMEOUT_SEC,
                inspection_id=str(inspection_id),
                mode=norm_mode,
                allow_partial_failure=True,
            )
        except InferenceTimeoutAPIError:
            await self._mark_inspection_failed(
                session_factory,
                inspection_id,
                f"Inference exceeded {self._settings.INFERENCE_TIMEOUT_SEC:.2f}s timeout.",
            )
            raise
        except asyncio.CancelledError:
            try:
                await asyncio.shield(
                    self._mark_inspection_failed(
                        session_factory,
                        inspection_id,
                        "Inference request cancelled before worker completion.",
                    )
                )
            except BaseException:
                pass
            raise
        except Exception as exc:
            await self._mark_inspection_failed(
                session_factory,
                inspection_id,
                f"Inference failed: {type(exc).__name__}.",
            )
            raise

        # Post-processing, QC evaluation, visualization, and atomic Phase 2 persistence
        visual_keys: List[str] = []
        try:
            pp_res: Optional[MaskPostProcessResult] = None
            if (
                dispatch_res.unet_prediction is not None
                and dispatch_res.unet_prediction.success
                and dispatch_res.unet_prediction.unet_output is not None
            ):
                pp_res = self._postprocessor.process_unet_mask(
                    dispatch_res.unet_prediction.unet_output.binary_mask,
                    original_size=(dispatch_res.input_width, dispatch_res.input_height),
                )

            evidence = evidence_from_phase5b(dispatch_res, pp_res)
            qc_policy = load_qc_policy(
                norm_cat, policy_dir=self._settings.QUALITY_POLICY_DIR
            )
            qc_decision: QCDecisionResult = self._qc_engine.evaluate(evidence, qc_policy)

            pc_display = None
            if (
                dispatch_res.patchcore_prediction is not None
                and dispatch_res.patchcore_prediction.success
                and dispatch_res.patchcore_prediction.patchcore_output is not None
            ):
                pc_display = prepare_patchcore_display_heatmap(
                    dispatch_res.patchcore_prediction.patchcore_output.anomaly_map,
                    output_size=(dispatch_res.input_width, dispatch_res.input_height),
                )

            visual_bundle = None
            if dispatch_res.original_rgb is not None:
                unet_prob = (
                    dispatch_res.unet_prediction.unet_output.probability_map
                    if (
                        dispatch_res.unet_prediction is not None
                        and dispatch_res.unet_prediction.success
                        and dispatch_res.unet_prediction.unet_output is not None
                    )
                    else None
                )
                visual_bundle = self._visualizer.render_bundle(
                    dispatch_res.original_rgb,
                    patchcore_display=pc_display,
                    unet_probability_map=unet_prob,
                    postprocess_result=pp_res,
                )

            stored_visuals = []
            if visual_bundle is not None:
                artifact_pairs = [
                    (ArtifactType.PATCHCORE_HEATMAP, visual_bundle.patchcore_heatmap_png),
                    (ArtifactType.UNET_PROBABILITY_MAP, visual_bundle.unet_probability_png),
                    (ArtifactType.UNET_BINARY_MASK, visual_bundle.unet_binary_mask_png),
                    (ArtifactType.UNET_BBOX_OVERLAY, visual_bundle.unet_bbox_overlay_png),
                    (ArtifactType.COMPOSITE_VISUALIZATION, visual_bundle.composite_inspection_png),
                ]
                for art_type, png_bytes in artifact_pairs:
                    if png_bytes is not None:
                        meta = self._artifact_store.store_bytes(
                            inspection_id=inspection_id,
                            artifact_type=art_type,
                            data=png_bytes,
                            content_type="image/png",
                        )
                        visual_keys.append(meta.storage_key)
                        stored_visuals.append(meta)

            async with AsyncUnitOfWork(session_factory) as uow:
                insp = await uow.inspections.get_by_id_or_raise(inspection_id)
                insp.lifecycle_status = (
                    "COMPLETED" if not dispatch_res.partial_failure else "PARTIAL_FAILURE"
                )
                insp.completed_at = utc_now()
                insp.processed_width = dispatch_res.processed_width
                insp.processed_height = dispatch_res.processed_height
                insp.total_duration_ms = dispatch_res.total_duration_ms
                if dispatch_res.errors:
                    insp.error_summary = "; ".join(
                        f"{k}: {v}" for k, v in sorted(dispatch_res.errors.items())
                    )

                if dispatch_res.mode in ("patchcore", "dual"):
                    await uow.model_executions.create(
                        self._build_patchcore_orm(inspection_id, norm_cat, dispatch_res)
                    )
                if dispatch_res.mode in ("unet", "dual"):
                    await uow.model_executions.create(
                        self._build_unet_orm(inspection_id, norm_cat, dispatch_res, pp_res)
                    )

                await uow.qc_decisions.create(
                    QCDecisionORM.from_qc_result(
                        inspection_id=inspection_id, result=qc_decision
                    )
                )

                for meta in stored_visuals:
                    await uow.artifacts.register(
                        ArtifactMetadataORM(
                            inspection_id=inspection_id,
                            artifact_type=meta.artifact_type.value,
                            storage_key=meta.storage_key,
                            content_type=meta.content_type,
                            size_bytes=meta.size_bytes,
                            sha256=meta.sha256,
                            created_at=meta.created_at,
                        )
                    )

        except Exception as exc:
            self._safe_cleanup_keys(visual_keys, inspection_id)
            await self._mark_inspection_failed(
                session_factory,
                inspection_id,
                f"Post-inference processing or persistence failed: {type(exc).__name__}.",
            )
            raise

        async with AsyncUnitOfWork(session_factory) as uow_read:
            saved = await uow_read.inspections.get_by_id_or_raise(
                inspection_id, include_relations=True
            )
            return orm_to_inspection_response(saved)

    @staticmethod
    def _build_patchcore_orm(
        inspection_id: uuid.UUID,
        category: str,
        dispatch_res: DispatchResult,
    ) -> ModelExecutionORM:
        pred = dispatch_res.patchcore_prediction
        if pred is not None and pred.success and pred.patchcore_output is not None:
            pc = pred.patchcore_output
            return ModelExecutionORM(
                inspection_id=inspection_id,
                category=category,
                model_type="patchcore",
                artifact_sha256=pc.artifact_sha256,
                model_protocol=pc.protocol,
                calibration_protocol=pc.calibration_protocol,
                execution_status="SUCCEEDED",
                duration_ms=pred.inference_duration_ms,
                score_space=pc.score_space,
                raw_anomaly_score=pc.anomaly_score,
                calibrated_threshold=pc.calibrated_threshold,
                is_anomaly=pc.is_anomaly,
            )
        return ModelExecutionORM(
            inspection_id=inspection_id,
            category=category,
            model_type="patchcore",
            model_protocol=dispatch_res.protocol,
            execution_status="FAILED",
            error_code="ERR_INFERENCE_FAILED",
            error_message=dispatch_res.errors.get("patchcore", "PatchCore inference failed."),
        )

    @staticmethod
    def _build_unet_orm(
        inspection_id: uuid.UUID,
        category: str,
        dispatch_res: DispatchResult,
        pp_res: Optional[MaskPostProcessResult],
    ) -> ModelExecutionORM:
        pred = dispatch_res.unet_prediction
        if pred is not None and pred.success and pred.unet_output is not None:
            un = pred.unet_output
            comps_summary = (
                [
                    {
                        "component_id": c.component_id,
                        "bbox": list(c.bbox),
                        "centroid": list(c.centroid),
                        "pixel_area": c.pixel_area,
                        "area_ratio_pct": c.area_ratio_pct,
                        "coordinate_space": c.coordinate_space,
                        "coordinate_convention": c.coordinate_convention,
                    }
                    for c in pp_res.components
                ]
                if pp_res is not None
                else None
            )
            defect_pixels = (
                pp_res.total_defect_pixels
                if pp_res is not None
                else un.predicted_defect_pixels
            )
            area_pct = (
                pp_res.total_defect_area_pct
                if pp_res is not None
                else un.predicted_defect_area_pct
            )
            comp_count = pp_res.defect_count if pp_res is not None else None
            return ModelExecutionORM(
                inspection_id=inspection_id,
                category=category,
                model_type="unet",
                artifact_sha256=un.checkpoint_sha256,
                execution_status="SUCCEEDED",
                duration_ms=pred.inference_duration_ms,
                score_space=un.score_space,
                calibrated_threshold=un.calibrated_threshold,
                has_defect_pixels=bool(defect_pixels > 0),
                component_count=comp_count,
                predicted_defect_pixels=defect_pixels,
                predicted_defect_area_pct=area_pct,
                max_probability=un.max_probability,
                mean_probability=un.mean_probability,
                components_summary=comps_summary,
            )
        return ModelExecutionORM(
            inspection_id=inspection_id,
            category=category,
            model_type="unet",
            execution_status="FAILED",
            error_code="ERR_INFERENCE_FAILED",
            error_message=dispatch_res.errors.get("unet", "U-Net inference failed."),
        )

    async def get_inspection(self, inspection_id: uuid.UUID) -> InspectionResponse:
        session_factory = self._require_session_factory()
        async with AsyncUnitOfWork(session_factory) as uow:
            record = await uow.inspections.get_by_id_or_raise(
                inspection_id, include_relations=True
            )
            return orm_to_inspection_response(record)
