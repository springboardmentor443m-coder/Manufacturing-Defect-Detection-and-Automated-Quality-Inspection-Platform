/**
 * Authoritative TypeScript contracts mirroring backend Pydantic schemas:
 * - src/api/schemas/inspection.py
 * - src/api/schemas/analytics.py
 * - src/api/schemas/models.py
 * - src/api/schemas/error.py
 */

export type ProductCategory = "bottle" | "metal_nut" | "tile";
export type ModelType = "patchcore" | "unet";
export type ModelMode = "patchcore" | "unet" | "dual";
export type ExecutionStatus = "SUCCEEDED" | "FAILED";
export type QCDisposition = "PASS" | "REVIEW" | "REWORK" | "REJECT" | "UNDECIDED";

export type ArtifactType =
  | "original_image"
  | "patchcore_heatmap"
  | "unet_probability_map"
  | "unet_binary_mask"
  | "unet_bbox_overlay"
  | "composite_visualization";

export interface ErrorResponse {
  error_code: string;
  message: string;
  request_id: string;
  details?: Record<string, unknown> | null;
}

export interface ComponentSummaryItem {
  component_id?: number;
  area_pixels?: number;
  bbox?: [number, number, number, number] | number[];
  centroid?: [number, number] | number[];
  max_probability?: number;
  mean_probability?: number;
  [key: string]: unknown;
}

export interface ModelExecutionSummarySchema {
  id: string;
  model_type: ModelType;
  execution_status: ExecutionStatus;
  score_space: string | null;
  raw_anomaly_score: number | null;
  calibrated_threshold: number | null;
  is_anomaly: boolean | null;
  has_defect_pixels: boolean | null;
  component_count: number | null;
  predicted_defect_pixels: number | null;
  predicted_defect_area_pct: number | null;
  max_probability: number | null;
  mean_probability: number | null;
  components_summary: ComponentSummaryItem[] | null;
  artifact_sha256: string | null;
  model_protocol: string | null;
  calibration_protocol: string | null;
  duration_ms: number | null;
  error_code: string | null;
  error_message: string | null;
}

export interface QCDecisionSummarySchema {
  id: string;
  disposition: QCDisposition;
  operational_status: string;
  model_agreement: string;
  policy_version: string;
  policy_configured: boolean;
  approval_status: string;
  reason_codes: string[];
  evaluated_rule_ids: string[];
  triggered_rule_ids: string[];
  skipped_rule_ids: string[];
  explanation: string;
  warnings: string[];
  decided_at: string;
}

export interface ArtifactLinkSchema {
  id: string;
  artifact_type: ArtifactType | string;
  content_type: string;
  size_bytes: number;
  sha256: string;
  created_at: string;
  download_url: string;
}

export interface InspectionResponse {
  inspection_id: string;
  category: string;
  model_mode: ModelMode;
  lifecycle_status: string;
  created_at: string;
  completed_at: string | null;
  original_filename: string | null;
  original_content_type: string | null;
  original_size_bytes: number | null;
  original_image_sha256: string | null;
  image_width: number | null;
  image_height: number | null;
  processed_width: number | null;
  processed_height: number | null;
  total_duration_ms: number | null;
  error_summary: string | null;
  model_executions: ModelExecutionSummarySchema[];
  qc_decision: QCDecisionSummarySchema | null;
  artifacts: ArtifactLinkSchema[];
}

export interface AnalyticsFilterSchema {
  category: string | null;
  start_date: string | null;
  end_date: string | null;
}

export interface AnalyticsOverviewResponse {
  filters: AnalyticsFilterSchema;
  total_inspections: number;
  completed_inspections: number;
  partial_failure_inspections: number;
  failed_inspections: number;
  counts_by_category: Record<string, number>;
  counts_by_lifecycle_status: Record<string, number>;
  counts_by_qc_disposition: Record<string, number>;
  counts_by_model_mode: Record<string, number>;
}

export interface ModelArtifactStatusSchema {
  available: boolean;
  verified: boolean;
  backbone: string | null;
  score_space: string;
  protocol: string | null;
  calibrated_threshold: number | null;
  artifact_sha256: string | null;
  verification_error: string | null;
}

export interface CategoryModelsSchema {
  category: string;
  supported_modes: string[];
  patchcore: ModelArtifactStatusSchema;
  unet: ModelArtifactStatusSchema;
}

export interface ModelsCatalogResponse {
  active_protocol: string;
  categories: CategoryModelsSchema[];
}

export interface SessionInspectionEntry {
  inspectionId: string;
  category: string;
  modelMode: ModelMode;
  lifecycleStatus: string;
  disposition: QCDisposition | null;
  originalFilename: string | null;
  createdAt: string;
}
