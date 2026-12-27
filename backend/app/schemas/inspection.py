"""Pydantic schemas for inspection requests, responses, and analytics."""

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field


class BoundingBox(BaseModel):
    x: int
    y: int
    width: int
    height: int
    area_px: int


class InspectionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    created_at: datetime
    category: str
    model_name: str
    model_version: str
    anomaly_score: float
    defect_area_px: int
    defect_area_pct: float
    region_count: int
    bounding_boxes: List[BoundingBox] = Field(default_factory=list)
    decision: str
    decision_reason: str
    inference_time_ms: float
    image_width: int
    image_height: int
    original_filename: str
    original_image_url: str
    mask_url: str
    heatmap_url: str
    overlay_url: str
    limitations: List[str] = Field(default_factory=list)


class InspectionListResponse(BaseModel):
    items: List[InspectionResponse]
    total: int
    page: int
    page_size: int


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    database: str
    environment: Optional[str] = None


class DailyCountItem(BaseModel):
    date: str
    total: int
    passed: int
    review: int
    rework: int
    reject: int


class CategoryDistributionItem(BaseModel):
    category: str
    count: int


class ModelUsageItem(BaseModel):
    model_name: str
    count: int
    avg_inference_time_ms: float
    avg_anomaly_score: float


class AnalyticsOverviewResponse(BaseModel):
    total_inspections: int
    passed_count: int
    review_count: int
    rework_count: int
    reject_count: int
    defect_detection_rate: float
    decision_breakdown: dict[str, int]
    daily_counts: List[DailyCountItem]
    category_distribution: List[CategoryDistributionItem]
    model_usage: List[ModelUsageItem]
    recent_inspections: List[InspectionResponse]


class ModelExperimentalMetrics(BaseModel):
    image_auroc: float
    pixel_auroc: float
    mean_dice: float
    image_recall: float
    image_fpr: float
    normal_pixel_fpr: float
    image_accuracy: Optional[float] = None


class CategoryModelDetail(BaseModel):
    display_name: str
    artifact_available: bool
    expected_artifact_path: str
    validated_thresholds: dict[str, float]
    known_defect_types: List[str] = Field(default_factory=list)


class ModelInfoItem(BaseModel):
    id: str
    name: str
    version: str
    architecture: str
    paradigm: str
    description: str
    supported_categories: List[str]
    artifact_available: bool
    expected_artifact_path: str
    validated_thresholds: dict[str, float]
    experimental_metrics: ModelExperimentalMetrics
    limitations: List[str]
    category_details: dict[str, CategoryModelDetail] = Field(default_factory=dict)


class ModelsResponse(BaseModel):
    supported_categories: List[str]
    models: List[ModelInfoItem]
    disclaimer: str


class LoginRequest(BaseModel):
    email: str
    password: str


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user_email: str
    user_name: str
    auth_mode: str = "demo_prototype"

