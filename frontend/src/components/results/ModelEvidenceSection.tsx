import type {
  ModelExecutionSummarySchema,
  ModelMode,
} from "../../types/api";
import {
  formatDurationMs,
  formatNumber,
  shortSha,
} from "../../utils/formatters";
import { StatusBadge } from "../common/StatusBadge";

interface ModelEvidenceSectionProps {
  modelMode: ModelMode;
  executions: ModelExecutionSummarySchema[];
  modelAgreement?: string | null;
}

function PatchCoreCard({ exec }: { exec: ModelExecutionSummarySchema }) {
  const succeeded = exec.execution_status === "SUCCEEDED";
  return (
    <article className="card" aria-labelledby="patchcore-evidence-heading">
      <div className="card-header">
        <div>
          <h3 id="patchcore-evidence-heading" className="card-title">
            PatchCore Evidence (Anomaly Detection)
          </h3>
          <p className="card-subtitle">
            Raw k-NN Euclidean distance — <strong>NOT a probability</strong>
          </p>
        </div>
        <StatusBadge
          label={succeeded ? "SUCCEEDED" : "FAILED"}
          tone={succeeded ? "pass" : "reject"}
        />
      </div>

      {!succeeded ? (
        <div className="alert alert--error" role="alert">
          <div>
            <strong>PatchCore Execution Failed</strong>
            <div>{exec.error_message ?? "Model execution did not complete."}</div>
            {exec.error_code && <div className="mono">Code: {exec.error_code}</div>}
          </div>
        </div>
      ) : (
        <dl className="kv-list">
          <dt>Raw Anomaly Score (Distance)</dt>
          <dd className="mono">
            {formatNumber(exec.raw_anomaly_score)} (Euclidean k-NN distance, not probability)
          </dd>

          <dt>Calibrated Threshold</dt>
          <dd className="mono">{formatNumber(exec.calibrated_threshold)}</dd>

          <dt>Anomaly Flag</dt>
          <dd>
            {exec.is_anomaly === null ? (
              "—"
            ) : (
              <StatusBadge
                label={exec.is_anomaly ? "Anomaly Detected" : "Within Normal Range"}
                tone={exec.is_anomaly ? "review" : "pass"}
              />
            )}
          </dd>

          <dt>Score Space</dt>
          <dd className="mono">{exec.score_space ?? "—"}</dd>

          <dt>Model / Calibration Protocol</dt>
          <dd className="mono">
            {exec.model_protocol ?? "—"} / {exec.calibration_protocol ?? "—"}
          </dd>

          <dt>Execution Time</dt>
          <dd>{formatDurationMs(exec.duration_ms)}</dd>

          <dt>Artifact SHA-256</dt>
          <dd className="mono">{shortSha(exec.artifact_sha256)}</dd>
        </dl>
      )}
    </article>
  );
}

function UNetCard({ exec }: { exec: ModelExecutionSummarySchema }) {
  const succeeded = exec.execution_status === "SUCCEEDED";
  const components = exec.components_summary ?? [];

  return (
    <article className="card" aria-labelledby="unet-evidence-heading">
      <div className="card-header">
        <div>
          <h3 id="unet-evidence-heading" className="card-title">
            U-Net Evidence (Defect Segmentation)
          </h3>
          <p className="card-subtitle">
            Pixel-level sigmoid probability mask and morphological region metrics
          </p>
        </div>
        <StatusBadge
          label={succeeded ? "SUCCEEDED" : "FAILED"}
          tone={succeeded ? "pass" : "reject"}
        />
      </div>

      {!succeeded ? (
        <div className="alert alert--error" role="alert">
          <div>
            <strong>U-Net Execution Failed</strong>
            <div>{exec.error_message ?? "Model execution did not complete."}</div>
            {exec.error_code && <div className="mono">Code: {exec.error_code}</div>}
          </div>
        </div>
      ) : (
        <>
          <dl className="kv-list">
            <dt>Defect Pixels Detected</dt>
            <dd>
              {exec.has_defect_pixels === null ? (
                "—"
              ) : (
                <StatusBadge
                  label={exec.has_defect_pixels ? "Yes (Defect Pixels)" : "No Defect Pixels"}
                  tone={exec.has_defect_pixels ? "review" : "pass"}
                />
              )}
            </dd>

            <dt>Predicted Defect Pixels</dt>
            <dd className="mono">{exec.predicted_defect_pixels ?? "—"}</dd>

            <dt>Defect Area Percentage</dt>
            <dd className="mono">
              {exec.predicted_defect_area_pct !== null &&
              exec.predicted_defect_area_pct !== undefined
                ? `${exec.predicted_defect_area_pct.toFixed(4)}%`
                : "—"}
            </dd>

            <dt>Connected Component Count</dt>
            <dd className="mono">{exec.component_count ?? "—"}</dd>

            <dt>Calibrated Threshold</dt>
            <dd className="mono">{formatNumber(exec.calibrated_threshold, 2)}</dd>

            <dt>Max / Mean Pixel Probability</dt>
            <dd className="mono">
              {formatNumber(exec.max_probability)} / {formatNumber(exec.mean_probability)}
            </dd>

            <dt>Score Space</dt>
            <dd className="mono">{exec.score_space ?? "—"}</dd>

            <dt>Execution Time</dt>
            <dd>{formatDurationMs(exec.duration_ms)}</dd>

            <dt>Artifact SHA-256</dt>
            <dd className="mono">{shortSha(exec.artifact_sha256)}</dd>
          </dl>

          {components.length > 0 && (
            <div style={{ marginTop: 16 }}>
              <h4 style={{ margin: "0 0 8px", fontSize: 13 }}>
                Detected Connected Components ({components.length})
              </h4>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>#</th>
                      <th>Area (px)</th>
                      <th>Bounding Box</th>
                      <th>Centroid</th>
                      <th>Max Prob</th>
                    </tr>
                  </thead>
                  <tbody>
                    {components.slice(0, 12).map((comp, idx) => (
                      <tr key={comp.component_id ?? idx}>
                        <td className="mono">{comp.component_id ?? idx + 1}</td>
                        <td className="mono">{comp.area_pixels ?? "—"}</td>
                        <td className="mono">
                          {Array.isArray(comp.bbox) ? `[${comp.bbox.join(", ")}]` : "—"}
                        </td>
                        <td className="mono">
                          {Array.isArray(comp.centroid)
                            ? `(${comp.centroid
                                .map((c) => (typeof c === "number" ? c.toFixed(1) : c))
                                .join(", ")})`
                            : "—"}
                        </td>
                        <td className="mono">
                          {typeof comp.max_probability === "number"
                            ? comp.max_probability.toFixed(4)
                            : "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </>
      )}
    </article>
  );
}

export function ModelEvidenceSection({
  modelMode,
  executions,
  modelAgreement,
}: ModelEvidenceSectionProps) {
  const patchcoreExec = executions.find((e) => e.model_type === "patchcore");
  const unetExec = executions.find((e) => e.model_type === "unet");

  return (
    <section aria-labelledby="model-evidence-section-heading">
      <div className="card-header" style={{ marginBottom: 10 }}>
        <div>
          <h3 id="model-evidence-section-heading" className="card-title">
            Model Inference Evidence
          </h3>
          <p className="card-subtitle">
            {modelMode === "dual"
              ? "Dual mode preserves separate PatchCore distance metrics and U-Net pixel probabilities without averaging or merging scores."
              : "Model output metrics reported strictly in their native score spaces."}
          </p>
        </div>
        {modelAgreement && (
          <StatusBadge label={`Model Agreement: ${modelAgreement}`} tone="info" />
        )}
      </div>

      {executions.length === 0 ? (
        <div className="card">
          <p className="form-help" style={{ margin: 0 }}>
            No model execution outputs were persisted for this inspection.
          </p>
        </div>
      ) : (
        <div className={patchcoreExec && unetExec ? "grid-2" : ""}>
          {patchcoreExec && <PatchCoreCard exec={patchcoreExec} />}
          {unetExec && <UNetCard exec={unetExec} />}
        </div>
      )}
    </section>
  );
}
