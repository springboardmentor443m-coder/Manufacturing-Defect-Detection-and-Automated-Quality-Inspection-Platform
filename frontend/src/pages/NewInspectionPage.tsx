import {
  useEffect,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
  type FormEvent,
} from "react";
import { useNavigate } from "react-router-dom";
import { UploadCloud, X } from "lucide-react";
import { ErrorBanner } from "../components/common/StateFeedback";
import { StatusBadge } from "../components/common/StatusBadge";
import { ModelAvailabilityPanel } from "../components/inspection/ModelAvailabilityPanel";
import { AppShell } from "../components/layout/AppShell";
import { useBackendStatus } from "../hooks/useBackendStatus";
import { ApiError } from "../services/apiClient";
import { inspectionService } from "../services/inspectionService";
import { recordSessionInspection } from "../services/sessionHistory";
import type { CategoryModelsSchema, ModelMode } from "../types/api";
import { formatBytes, formatCategoryLabel } from "../utils/formatters";
import {
  MAX_UPLOAD_SIZE_BYTES_DEFAULT,
  validateUploadFile,
} from "../utils/validation";

const FALLBACK_CATEGORIES = ["bottle", "metal_nut", "tile"];
const ALL_MODES: Array<{ value: ModelMode; label: string; description: string }> = [
  {
    value: "dual",
    label: "Dual (PatchCore + U-Net)",
    description:
      "Runs both anomaly detection and pixel segmentation sequentially in separate score spaces.",
  },
  {
    value: "patchcore",
    label: "PatchCore",
    description:
      "Unsupervised anomaly detection returning Euclidean k-NN distance and localization heatmap.",
  },
  {
    value: "unet",
    label: "U-Net",
    description:
      "Supervised segmentation returning calibrated binary defect mask and region geometry.",
  },
];

function isModeAvailableForCategory(
  entry: CategoryModelsSchema | undefined,
  mode: ModelMode
): { available: boolean; reason?: string } {
  if (!entry) {
    return { available: true };
  }
  if (entry.supported_modes.includes(mode)) {
    return { available: true };
  }
  if (mode === "patchcore") {
    return {
      available: false,
      reason:
        entry.patchcore.verification_error ??
        "PatchCore artifact is unavailable or failed verification.",
    };
  }
  if (mode === "unet") {
    return {
      available: false,
      reason:
        entry.unet.verification_error ??
        "U-Net artifact is unavailable or failed verification.",
    };
  }
  return {
    available: false,
    reason:
      entry.patchcore.verification_error ??
      entry.unet.verification_error ??
      "Dual mode requires both PatchCore and U-Net artifacts to pass verification.",
  };
}

export function NewInspectionPage() {
  const navigate = useNavigate();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const { catalog, connected, checking, error: catalogError, refresh: refreshCatalog } =
    useBackendStatus();

  const categoryEntries = catalog?.categories ?? [];
  const categories =
    categoryEntries.length > 0
      ? categoryEntries.map((c) => c.category)
      : FALLBACK_CATEGORIES;

  const [category, setCategory] = useState<string>(categories[0] ?? "bottle");
  const [modelMode, setModelMode] = useState<ModelMode>("dual");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState<boolean>(false);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [submitError, setSubmitError] = useState<ApiError | Error | null>(null);
  const [submitting, setSubmitting] = useState<boolean>(false);

  useEffect(() => {
    if (categories.length > 0 && !categories.includes(category)) {
      setCategory(categories[0]!);
    }
  }, [categories, category]);

  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(selectedFile);
    setPreviewUrl(url);
    return () => {
      URL.revokeObjectURL(url);
    };
  }, [selectedFile]);

  const activeCategoryEntry = categoryEntries.find((c) => c.category === category);
  const modeAvailability = isModeAvailableForCategory(activeCategoryEntry, modelMode);

  // If the currently chosen mode becomes unavailable per /models, auto-switch to first supported mode if any
  useEffect(() => {
    if (
      activeCategoryEntry &&
      activeCategoryEntry.supported_modes.length > 0 &&
      !activeCategoryEntry.supported_modes.includes(modelMode)
    ) {
      const next = activeCategoryEntry.supported_modes[0];
      if (next === "patchcore" || next === "unet" || next === "dual") {
        setModelMode(next);
      }
    }
  }, [activeCategoryEntry, modelMode]);

  function handleFileChosen(file: File | null) {
    setSubmitError(null);
    if (!file) {
      setSelectedFile(null);
      setValidationError(null);
      return;
    }
    const res = validateUploadFile(file, MAX_UPLOAD_SIZE_BYTES_DEFAULT);
    if (!res.valid) {
      setSelectedFile(null);
      setValidationError(res.error ?? "Invalid file selected.");
      return;
    }
    setValidationError(null);
    setSelectedFile(file);
  }

  function handleInputChange(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0] ?? null;
    handleFileChosen(file);
  }

  function handleDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    const file = e.dataTransfer.files?.[0] ?? null;
    handleFileChosen(file);
  }

  function handleClearFile() {
    setSelectedFile(null);
    setValidationError(null);
    setSubmitError(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  }

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setSubmitError(null);

    const check = validateUploadFile(selectedFile, MAX_UPLOAD_SIZE_BYTES_DEFAULT);
    if (!check.valid || !selectedFile) {
      setValidationError(check.error ?? "Select a valid image before submitting.");
      return;
    }

    if (activeCategoryEntry && !modeAvailability.available) {
      setValidationError(
        modeAvailability.reason ??
          "Selected inference mode is unavailable for this category."
      );
      return;
    }

    setSubmitting(true);
    try {
      const response = await inspectionService.submitInspection({
        image: selectedFile,
        category,
        modelMode,
      });
      recordSessionInspection(response);
      navigate(`/inspections/${response.inspection_id}`, {
        state: { initialInspection: response },
      });
    } catch (err: unknown) {
      setSubmitError(
        err instanceof Error ? err : new Error("Inspection submission failed.")
      );
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <AppShell
      pageTitle="New Quality Inspection"
      pageSubtitle="Upload a PNG or JPEG component image for synchronous PatchCore / U-Net inspection via POST /inspections."
    >
      {catalogError && !connected && (
        <ErrorBanner
          title="Backend Model Catalog Unavailable"
          error={catalogError}
          onRetry={refreshCatalog}
        />
      )}

      <section className="card" aria-labelledby="new-inspection-form-heading">
        <div className="card-header">
          <div>
            <h3 id="new-inspection-form-heading" className="card-title">
              Inspection Submission Form
            </h3>
            <p className="card-subtitle">
              Backend validates PNG/JPEG image format, 16×16 to 4096×4096 pixels, max 15 MB,
              and cryptographic model integrity prior to inference.
            </p>
          </div>
          {checking ? (
            <StatusBadge label="Verifying Models" tone="info" />
          ) : activeCategoryEntry ? (
            <StatusBadge
              label={
                activeCategoryEntry.supported_modes.length > 0
                  ? `${formatCategoryLabel(category)} Verified`
                  : `${formatCategoryLabel(category)} Unavailable`
              }
              tone={
                activeCategoryEntry.supported_modes.length > 0 ? "pass" : "reject"
              }
            />
          ) : null}
        </div>

        <form onSubmit={handleSubmit} noValidate style={{ display: "flex", flexDirection: "column", gap: 20 }}>
          <div className="form-grid">
            <div className="form-field">
              <label htmlFor="inspection-category" className="form-label">
                Product Category
              </label>
              <select
                id="inspection-category"
                className="form-select"
                value={category}
                onChange={(e) => {
                  setCategory(e.target.value);
                  setValidationError(null);
                  setSubmitError(null);
                }}
                disabled={submitting}
              >
                {categories.map((cat) => {
                  const entry = categoryEntries.find((c) => c.category === cat);
                  const blocked = entry && entry.supported_modes.length === 0;
                  return (
                    <option key={cat} value={cat}>
                      {formatCategoryLabel(cat)}
                      {blocked ? " (Models Unavailable)" : ""}
                    </option>
                  );
                })}
              </select>
              <span className="form-help">
                Backend identifier: <span className="mono">{category}</span>
              </span>
            </div>

            <fieldset
              className="form-field"
              style={{ border: "none", padding: 0, margin: 0 }}
            >
              <legend className="form-label" style={{ marginBottom: 6 }}>
                Inference Mode
              </legend>
              <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                {ALL_MODES.map((m) => {
                  const avail = isModeAvailableForCategory(activeCategoryEntry, m.value);
                  return (
                    <label
                      key={m.value}
                      style={{
                        display: "flex",
                        alignItems: "flex-start",
                        gap: 8,
                        padding: "8px 10px",
                        border: "1px solid var(--border-subtle)",
                        borderRadius: "var(--radius-md)",
                        backgroundColor:
                          modelMode === m.value
                            ? "var(--accent-primary-soft)"
                            : "var(--bg-surface)",
                        opacity: avail.available ? 1 : 0.6,
                        cursor: avail.available && !submitting ? "pointer" : "not-allowed",
                      }}
                    >
                      <input
                        type="radio"
                        name="model_mode"
                        value={m.value}
                        checked={modelMode === m.value}
                        onChange={() => {
                          setModelMode(m.value);
                          setValidationError(null);
                        }}
                        disabled={submitting || !avail.available}
                        style={{ marginTop: 3 }}
                      />
                      <div>
                        <div style={{ fontWeight: 600 }}>
                          {m.label}{" "}
                          {!avail.available && (
                            <span style={{ color: "var(--status-reject-fg)", fontSize: 12 }}>
                              (Unavailable)
                            </span>
                          )}
                        </div>
                        <div className="form-help">
                          {avail.available ? m.description : avail.reason}
                        </div>
                      </div>
                    </label>
                  );
                })}
              </div>
            </fieldset>
          </div>

          <div className="form-field">
            <label htmlFor="inspection-image-input" className="form-label">
              Component Image (PNG or JPEG, max 15 MB)
            </label>

            <input
              ref={fileInputRef}
              id="inspection-image-input"
              type="file"
              accept=".png,.jpg,.jpeg,image/png,image/jpeg"
              onChange={handleInputChange}
              disabled={submitting}
              className="form-input"
              style={{ marginBottom: 8 }}
            />

            {!selectedFile ? (
              <div
                className={`dropzone ${dragActive ? "dropzone--active" : ""}`}
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragActive(true);
                }}
                onDragLeave={() => setDragActive(false)}
                onDrop={handleDrop}
                onClick={() => fileInputRef.current?.click()}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    fileInputRef.current?.click();
                  }
                }}
                aria-label="Drop PNG or JPEG image here or press Enter to choose file"
              >
                <UploadCloud size={28} style={{ color: "var(--accent-primary)" }} aria-hidden="true" />
                <div style={{ fontWeight: 600, marginTop: 8 }}>
                  Drag and drop an inspection image here, or click to browse
                </div>
                <div className="form-help" style={{ marginTop: 4 }}>
                  Accepted: PNG (.png), JPEG (.jpg, .jpeg) up to 15 MB.
                </div>
              </div>
            ) : (
              <div className="dropzone-preview">
                {previewUrl && (
                  <img
                    src={previewUrl}
                    alt={`Selected inspection preview: ${selectedFile.name}`}
                    className="dropzone-thumb"
                  />
                )}
                <div style={{ flex: 1, minWidth: 180 }}>
                  <div style={{ fontWeight: 600 }}>{selectedFile.name}</div>
                  <div className="form-help">
                    Size: {formatBytes(selectedFile.size)} | MIME:{" "}
                    {selectedFile.type || "detected by extension"}
                  </div>
                </div>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={handleClearFile}
                  disabled={submitting}
                >
                  <X size={14} aria-hidden="true" />
                  Remove / Replace
                </button>
              </div>
            )}
          </div>

          {validationError && (
            <ErrorBanner title="Validation Error" error={validationError} />
          )}

          {submitError && (
            <ErrorBanner
              title="Inspection Request Failed"
              error={submitError}
            />
          )}

          <div style={{ display: "flex", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
            <button
              type="submit"
              className="btn btn-primary"
              disabled={
                submitting ||
                (activeCategoryEntry !== undefined && !modeAvailability.available)
              }
            >
              {submitting ? "Running Inspection..." : "Run Quality Inspection"}
            </button>
            {submitting && (
              <span className="form-help" role="status" aria-live="polite">
                Uploading image and running synchronous backend inference...
              </span>
            )}
          </div>
        </form>
      </section>

      {catalog && (
        <ModelAvailabilityPanel catalog={catalog} selectedCategory={category} />
      )}
    </AppShell>
  );
}
