import type { ModelsCatalogResponse } from "../../types/api";
import { formatCategoryLabel, formatNumber, shortSha } from "../../utils/formatters";
import { StatusBadge } from "../common/StatusBadge";

interface ModelAvailabilityPanelProps {
  catalog: ModelsCatalogResponse;
  selectedCategory?: string;
}

export function ModelAvailabilityPanel({
  catalog,
  selectedCategory,
}: ModelAvailabilityPanelProps) {
  return (
    <section className="card" aria-labelledby="model-availability-heading">
      <div className="card-header">
        <div>
          <h3 id="model-availability-heading" className="card-title">
            Registered Model Availability & Verification
          </h3>
          <p className="card-subtitle">
            Authoritative backend verification from <span className="mono">GET /models</span>{" "}
            (Active protocol: <span className="mono">{catalog.active_protocol}</span>)
          </p>
        </div>
      </div>

      <div className="table-wrap">
        <table className="data-table">
          <thead>
            <tr>
              <th>Category</th>
              <th>Supported Modes</th>
              <th>PatchCore (Anomaly)</th>
              <th>U-Net (Segmentation)</th>
            </tr>
          </thead>
          <tbody>
            {catalog.categories.map((cat) => {
              const isSelected = selectedCategory === cat.category;
              return (
                <tr
                  key={cat.category}
                  style={
                    isSelected
                      ? { backgroundColor: "var(--accent-primary-soft)" }
                      : undefined
                  }
                >
                  <td>
                    <strong>{formatCategoryLabel(cat.category)}</strong>
                    <div className="mono" style={{ color: "var(--text-muted)" }}>
                      {cat.category}
                    </div>
                  </td>
                  <td>
                    {cat.supported_modes.length > 0 ? (
                      <span className="mono">{cat.supported_modes.join(", ")}</span>
                    ) : (
                      <StatusBadge label="None Available" tone="reject" />
                    )}
                  </td>
                  <td>
                    <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                      <StatusBadge
                        label={
                          cat.patchcore.available && cat.patchcore.verified
                            ? "Verified"
                            : "Unavailable"
                        }
                        tone={
                          cat.patchcore.available && cat.patchcore.verified
                            ? "pass"
                            : "reject"
                        }
                      />
                      <span className="form-help">
                        Backbone: {cat.patchcore.backbone ?? "—"} | Threshold:{" "}
                        <span className="mono">
                          {formatNumber(cat.patchcore.calibrated_threshold)}
                        </span>
                      </span>
                      <span className="mono" style={{ color: "var(--text-muted)" }}>
                        SHA: {shortSha(cat.patchcore.artifact_sha256)}
                      </span>
                      {cat.patchcore.verification_error && (
                        <span className="form-help" style={{ color: "var(--status-reject-fg)" }}>
                          {cat.patchcore.verification_error}
                        </span>
                      )}
                    </div>
                  </td>
                  <td>
                    <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                      <StatusBadge
                        label={
                          cat.unet.available && cat.unet.verified
                            ? "Verified"
                            : "Unavailable"
                        }
                        tone={
                          cat.unet.available && cat.unet.verified ? "pass" : "reject"
                        }
                      />
                      <span className="form-help">
                        Backbone: {cat.unet.backbone ?? "—"} | Threshold:{" "}
                        <span className="mono">
                          {formatNumber(cat.unet.calibrated_threshold, 2)}
                        </span>
                      </span>
                      <span className="mono" style={{ color: "var(--text-muted)" }}>
                        SHA: {shortSha(cat.unet.artifact_sha256)}
                      </span>
                      {cat.unet.verification_error && (
                        <span className="form-help" style={{ color: "var(--status-reject-fg)" }}>
                          {cat.unet.verification_error}
                        </span>
                      )}
                    </div>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}
