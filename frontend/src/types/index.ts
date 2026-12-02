export type UserRole = 'quality_engineer' | 'supervisor' | 'admin';

export interface User {
  id: number;
  email: string;
  full_name: string | null;
  role: UserRole;
  is_active: boolean;
  created_at: string;
  updated_at: string;
}

export interface AuthResponse {
  access_token: string;
  token_type: string;
  role: UserRole;
  user_id: number;
  email: string;
  full_name: string | null;
}

export interface Product {
  id: number;
  name: string;
  sku: string;
  description: string | null;
  is_active: boolean;
  created_at: string;
  updated_at: string;
}

export interface Defect {
  id: number;
  inspection_id: number;
  defect_type: string;
  confidence: number;
  bounding_box?: Record<string, any> | null;
  segmentation_mask_path?: string | null;
  size_score: number;
  location_score: number;
  defect_type_score: number;
  confidence_score: number;
  severity_score: number;
  area_px?: number | null;
  area_percent?: number | null;
  centroid?: { x: number; y: number } | null;
  is_border_touching?: boolean | null;
  severity_mode?: string | null;
  severity_level?: 'Low' | 'Medium' | 'High' | 'Critical' | string | null;
  created_at: string;
}

export interface Report {
  id: number;
  inspection_id: number;
  summary: string | null;
  notes: string | null;
  generated_by: number | null;
  report_data?: Record<string, any> | null;
  created_at: string;
}

export interface QualityMetricDetail {
  value: number;
  status: 'pass' | 'warn' | 'fail';
  label: string;
  unit: string;
}

export interface QualityReport {
  inspection_id?: number;
  verdict: 'pass' | 'warn' | 'fail';
  overall_score: number;
  reasons: string[];
  resolution: {
    width: number;
    height: number;
    megapixels?: number;
    aspect_ratio?: number;
  };
  blur_score: number;
  brightness: number;
  contrast: number;
  noise_estimate: number;
  metrics_breakdown: Record<string, QualityMetricDetail>;
  features?: {
    edges?: {
      edge_pixel_count: number;
      edge_density_pct: number;
      mean_gradient_magnitude: number;
    };
    texture?: {
      mean_intensity: number;
      std_intensity: number;
      variance: number;
      entropy: number;
      uniformity_energy: number;
      skewness: number;
    };
    shape?: {
      contour_count: number;
      dominant_area_px: number;
      dominant_perimeter_px: number;
      circularity: number;
      solidity: number;
      aspect_ratio: number;
      bounding_box?: { x: number; y: number; width: number; height: number };
    };
    edge_preview_data_url?: string | null;
  };
  original_image_url?: string;
  processed_image_url?: string | null;
}

export interface PreprocessingConfig {
  do_validate: boolean;
  do_resize: boolean;
  target_width: number;
  target_height: number;
  keep_aspect_ratio: boolean;
  do_denoise: boolean;
  denoise_method: 'gaussian' | 'median' | 'bilateral';
  denoise_kernel_size: number;
  do_clahe: boolean;
  clahe_clip_limit: number;
  clahe_grid_size: number;
  do_edge_detection: boolean;
  edge_low_threshold: number;
  edge_high_threshold: number;
  do_roi_extraction: boolean;
  roi_mode: 'center' | 'bbox' | 'auto_foreground';
  roi_margin_percent: number;
}

export interface PreprocessResponse {
  inspection_id: number;
  message: string;
  processed_image_url: string;
  processed_image_path: string;
  quality_verdict: 'pass' | 'warn' | 'fail';
  quality_score: number;
  pipeline_metadata: Record<string, any>;
  quality_report: QualityReport;
}

export interface MLAnalysis {
  decision_raw?: 'PASS' | 'FAIL' | 'REVIEW';
  patchcore_score?: number;
  patchcore_threshold?: number;
  patchcore_flag?: boolean;
  unet_max_prob?: number;
  unet_threshold?: number;
  unet_flag?: boolean;
  mask_area_px?: number;
  mask_area_percent?: number;
  bounding_box?: { xmin: number; ymin: number; xmax: number; ymax: number } | null;
  centroid?: { x: number; y: number } | null;
  connected_component_count?: number;
  out_of_domain?: boolean;
  out_of_domain_warning?: string | null;
  model_scope?: string;
  model_versions?: { unet?: string; patchcore?: string };
  inference_time_ms?: { unet_ms?: number; patchcore_ms?: number; total_ms?: number };
  overlays?: {
    unet_mask_url?: string;
    patchcore_heatmap_url?: string;
    combined_url?: string;
    unet_mask_path?: string;
    patchcore_heatmap_path?: string;
    combined_path?: string;
  };
}

export interface Inspection {
  id: number;
  product_id: number;
  image_path: string;
  original_filename?: string | null;
  file_size_bytes?: number | null;
  image_width?: number | null;
  image_height?: number | null;
  mime_type?: string | null;
  image_url?: string | null;
  processed_image_path?: string | null;
  processed_image_url?: string | null;
  quality_score?: number | null;
  quality_verdict?: 'pass' | 'warn' | 'fail' | null;
  quality_report?: QualityReport | null;
  preprocessing_config?: Record<string, any> | null;
  extra_metadata?: Record<string, any> | null;
  ground_truth_label?: string | null;
  ground_truth_defect_type?: string | null;
  ml_analysis?: MLAnalysis | null;
  severity_level?: 'Low' | 'Medium' | 'High' | 'Critical' | string | null;
  severity_mode?: string | null;
  decision_config_version?: string | null;
  quality_decision?: QualityDecision | null;
  status: 'pending' | 'processing' | 'completed' | 'failed';
  decision: 'pass' | 'fail' | 'rework' | 'manual_review' | null;
  overall_severity: number;
  created_by: number;
  created_at: string;
  updated_at: string;
  defects?: Defect[];
  reports?: Report[];
}

export interface BatchAnalyzeResponse {
  total: number;
  completed: number;
  failed: number;
  inspections: Inspection[];
  errors: UploadErrorItem[];
}

export interface InspectionListResponse {
  items: Inspection[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface UploadErrorItem {
  filename: string;
  error: string;
}

export interface BatchUploadResponse {
  total: number;
  successful: number;
  failed: number;
  inspections: Inspection[];
  errors: UploadErrorItem[];
}

export interface QualityComponentScore {
  component_index: number;
  area_px: number;
  area_percent: number;
  bounding_box?: { xmin: number; ymin: number; xmax: number; ymax: number } | null;
  centroid?: { x: number; y: number } | null;
  max_prob?: number;
  dominant_zone: string;
  zone_overlaps?: Record<string, number>;
  border_touching: boolean;
  sub_scores: {
    size: number;
    location: number;
    defect_type: number;
    confidence?: number | null;
  };
  severity_score: number;
  severity_level: string;
}

export interface QualityDecision {
  final_decision: 'PASS' | 'REWORK' | 'REVIEW' | 'REJECT' | string;
  base_candidate: string;
  severity_score: number;
  severity_level: 'Low' | 'Medium' | 'High' | 'Critical' | string;
  severity_mode: 'guide_mode' | 'pdf_mode' | string;
  sub_scores: {
    size: number;
    location: number;
    defect_type: number;
    confidence?: number | null;
  };
  resolved_defect_type: string;
  type_unknown: boolean;
  border_touching: boolean;
  dominant_zone: string;
  components: QualityComponentScore[];
  review_triggers: string[];
  reasons: string[];
  recommended_action: string;
  config_version: string;
  decided_at: string;
  manual_review?: {
    action: string;
    previous_decision: string;
    new_decision: string;
    comment: string;
    reviewer_id: number;
    reviewer_email: string;
    reviewer_role: string;
    reviewed_at: string;
  };
}

export interface DecisionAuditLog {
  id: number;
  inspection_id: number;
  action: string;
  previous_decision?: string | null;
  new_decision: string;
  severity_score?: number | null;
  severity_level?: string | null;
  severity_mode?: string | null;
  config_version?: string | null;
  actor_type: string;
  actor_user_id?: number | null;
  actor_role?: string | null;
  comment?: string | null;
  inputs_snapshot?: Record<string, any> | null;
  outputs_snapshot?: Record<string, any> | null;
  created_at: string;
}

export interface ReviewQueueResponse {
  total: number;
  items: Inspection[];
}

export interface DecisionConfigOut {
  config: Record<string, any>;
  yaml_text: string;
}
