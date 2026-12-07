import { useCallback, useEffect, useState } from "react";
import { Link, useLocation, useParams } from "react-router-dom";
import { PlusSquare, RefreshCw } from "lucide-react";
import { ErrorBanner, LoadingPanel } from "../components/common/StateFeedback";
import { LifecycleBadge } from "../components/common/StatusBadge";
import { AppShell } from "../components/layout/AppShell";
import { ArtifactGallery } from "../components/results/ArtifactGallery";
import { ModelEvidenceSection } from "../components/results/ModelEvidenceSection";
import { QCEvaluationCard } from "../components/results/QCEvaluationCard";
import { ApiError } from "../services/apiClient";
import { inspectionService } from "../services/inspectionService";
import { recordSessionInspection } from "../services/sessionHistory";
import type { InspectionResponse } from "../types/api";
import {
  formatBytes,
  formatCategoryLabel,
  formatDurationMs,
  formatModelModeLabel,
  formatTimestamp,
  shortSha,
} from "../utils/formatters";

interface LocationState {
  initialInspection?: InspectionResponse;
}

export function InspectionResultsPage() {
  const { inspectionId = "" } = useParams<{ inspectionId: string }>();
  const location = useLocation();
  const routeState = (location.state as LocationState | null) ?? null;

  const matchedInitial =
    routeState?.initialInspection?.inspection_id === inspectionId
      ? routeState.initialInspection
      : null;

  const [inspection, setInspection] = useState<InspectionResponse | null>(
    matchedInitial
  );
  const [loading, setLoading] = useState<boolean>(!matchedInitial);
  const [error, setError] = useState<ApiError | Error | null>(null);

  const loadFromBackend = useCallback(
    (signal?: AbortSignal) => {
      if (!inspectionId) return Promise.resolve();
      setLoading(true);
      setError(null);
      return inspectionService
        .getInspection(inspectionId, signal)
        .then((res) => {
          if (!signal?.aborted) {
            setInspection(res);
            recordSessionInspection(res);
            setLoading(false);
          }
        })
        .catch((err: unknown) => {
          if (signal?.aborted) return;
          setError(
            err instanceof Error
              ? err
              : new Error("Failed to load inspection record.")
          );
          setLoading(false);
        });
    },
    [inspectionId]
  );

  useEffect(() => {
    if (matchedInitial) {
      setInspection(matchedInitial);
      recordSessionInspection(matchedInitial);
      setLoading(false);
      setError(null);
      return;
    }
    const controller = new AbortController();
    void loadFromBackend(controller.signal);
    return () => controller.abort();
  }, [inspectionId, matchedInitial, loadFromBackend]);

  return (
    <AppShell
      pageTitle="Inspection Results"
      pageSubtitle={
        inspectionId
          ? `Inspection ID: ${inspectionId}`
          : "Persisted inspection outcome, model evidence, and localization artifacts."
      }
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10 }}>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => void loadFromBackend()}
            disabled={loading}
          >
            <RefreshCw size={14} aria-hidden="true" />
            Refresh from Backend
          </button>
          <Link to="/inspections/new" className="btn btn-primary btn-sm">
            <PlusSquare size={14} aria-hidden="true" />
            New Inspection
          </Link>
        </div>
        <Link to="/inspections/history" className="btn btn-sm">
          Lookup Another Inspection ID
        </Link>
      </div>

      {loading && !inspection && (
        <LoadingPanel label="Loading inspection details from GET /inspections/{id}..." />
      )}

      {error && (
        <ErrorBanner
          title="Unable to Load Inspection"
          error={error}
          onRetry={() => void loadFromBackend()}
        />
      )}

      {inspection && (
        <>
          <section className="card" aria-labelledby="inspection-summary-heading">
            <div className="card-header">
              <div>
                <h3 id="inspection-summary-heading" className="card-title">
                  Inspection Summary
                </h3>
                <p className="card-subtitle">
                  Category: {formatCategoryLabel(inspection.category)} | Mode:{" "}
                  {formatModelModeLabel(inspection.model_mode)}
                </p>
              </div>
              <LifecycleBadge status={inspection.lifecycle_status} />
            </div>

            {inspection.error_summary && (
              <div className="alert alert--warning" style={{ marginBottom: 14 }} role="note">
                <div>
                  <strong>Backend Error Summary:</strong> {inspection.error_summary}
                </div>
              </div>
            )}

            <dl className="kv-list">
              <dt>Inspection ID</dt>
              <dd className="mono">{inspection.inspection_id}</dd>

              <dt>Product Category / Mode</dt>
              <dd>
                {formatCategoryLabel(inspection.category)} ({inspection.category}) |{" "}
                {formatModelModeLabel(inspection.model_mode)}
              </dd>

              <dt>Created / Completed</dt>
              <dd>
                {formatTimestamp(inspection.created_at)} /{" "}
                {formatTimestamp(inspection.completed_at)}
              </dd>

              <dt>Total Duration</dt>
              <dd>{formatDurationMs(inspection.total_duration_ms)}</dd>

              <dt>Original File</dt>
              <dd>
                {inspection.original_filename ?? "—"} (
                {inspection.original_content_type ?? "—"},{" "}
                {formatBytes(inspection.original_size_bytes)})
              </dd>

              <dt>Dimensions (Input / Processed)</dt>
              <dd className="mono">
                {inspection.image_width && inspection.image_height
                  ? `${inspection.image_width}×${inspection.image_height}`
                  : "—"}{" "}
                /{" "}
                {inspection.processed_width && inspection.processed_height
                  ? `${inspection.processed_width}×${inspection.processed_height}`
                  : "—"}
              </dd>

              <dt>Original Image SHA-256</dt>
              <dd className="mono">{shortSha(inspection.original_image_sha256)}</dd>
            </dl>
          </section>

          <QCEvaluationCard decision={inspection.qc_decision} />

          <ModelEvidenceSection
            modelMode={inspection.model_mode}
            executions={inspection.model_executions}
            modelAgreement={inspection.qc_decision?.model_agreement}
          />

          <ArtifactGallery
            inspectionId={inspection.inspection_id}
            artifacts={inspection.artifacts}
          />
        </>
      )}
    </AppShell>
  );
}
