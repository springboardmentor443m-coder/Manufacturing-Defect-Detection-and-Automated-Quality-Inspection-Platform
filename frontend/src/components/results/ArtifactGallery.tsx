import { useEffect, useMemo, useState } from "react";
import { Columns2, Maximize2, X } from "lucide-react";
import { inspectionService } from "../../services/inspectionService";
import type { ArtifactLinkSchema } from "../../types/api";
import { formatArtifactMeta, formatBytes, shortSha } from "../../utils/formatters";
import { ErrorBanner } from "../common/StateFeedback";

interface ArtifactGalleryProps {
  inspectionId: string;
  artifacts: ArtifactLinkSchema[];
}

interface LoadedBlobState {
  objectUrl: string;
  sha256: string | null;
  contentType: string;
}

const ARTIFACT_ORDER = [
  "composite_visualization",
  "unet_bbox_overlay",
  "patchcore_heatmap",
  "unet_probability_map",
  "unet_binary_mask",
  "original_image",
];

function useArtifactImage(inspectionId: string, artifactType: string | null) {
  const [image, setImage] = useState<LoadedBlobState | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<Error | null>(null);
  const [reloadTick, setReloadTick] = useState(0);

  useEffect(() => {
    if (!artifactType) {
      setImage(null);
      setLoading(false);
      setError(null);
      return;
    }

    const controller = new AbortController();
    let activeObjectUrl: string | null = null;
    setLoading(true);
    setError(null);

    inspectionService
      .fetchOverlay(inspectionId, artifactType, controller.signal)
      .then((res) => {
        if (controller.signal.aborted) {
          URL.revokeObjectURL(res.objectUrl);
          return;
        }
        activeObjectUrl = res.objectUrl;
        setImage({
          objectUrl: res.objectUrl,
          sha256: res.sha256,
          contentType: res.contentType,
        });
        setLoading(false);
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) {
          return;
        }
        setImage(null);
        setError(err instanceof Error ? err : new Error("Failed to load visual artifact."));
        setLoading(false);
      });

    return () => {
      controller.abort();
      if (activeObjectUrl) {
        URL.revokeObjectURL(activeObjectUrl);
      }
    };
  }, [inspectionId, artifactType, reloadTick]);

  return {
    image,
    loading,
    error,
    retry: () => setReloadTick((n) => n + 1),
  };
}

export function ArtifactGallery({ inspectionId, artifacts }: ArtifactGalleryProps) {
  const orderedArtifacts = useMemo(() => {
    return [...artifacts].sort((a, b) => {
      const ia = ARTIFACT_ORDER.indexOf(a.artifact_type);
      const ib = ARTIFACT_ORDER.indexOf(b.artifact_type);
      return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
    });
  }, [artifacts]);

  const hasOriginal = orderedArtifacts.some((a) => a.artifact_type === "original_image");
  const defaultSelected = orderedArtifacts[0]?.artifact_type ?? null;

  const [selectedType, setSelectedType] = useState<string | null>(defaultSelected);
  const [compareOriginal, setCompareOriginal] = useState<boolean>(
    hasOriginal && orderedArtifacts.length > 1
  );
  const [zoomed, setZoomed] = useState<{ title: string; url: string } | null>(null);

  useEffect(() => {
    setSelectedType(defaultSelected);
  }, [defaultSelected]);

  useEffect(() => {
    if (!zoomed) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setZoomed(null);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [zoomed]);

  const selectedArtifact = orderedArtifacts.find(
    (a) => a.artifact_type === selectedType
  );
  const primaryState = useArtifactImage(inspectionId, selectedType);
  const originalState = useArtifactImage(
    inspectionId,
    compareOriginal && hasOriginal && selectedType !== "original_image"
      ? "original_image"
      : null
  );

  if (orderedArtifacts.length === 0) {
    return (
      <section className="card" aria-labelledby="visual-artifacts-heading">
        <h3 id="visual-artifacts-heading" className="card-title">
          Inspection Visual Artifacts
        </h3>
        <p className="form-help" style={{ marginTop: 8, marginBottom: 0 }}>
          No image artifacts were persisted for this inspection.
        </p>
      </section>
    );
  }

  const activeMeta = selectedType ? formatArtifactMeta(selectedType) : null;

  return (
    <section className="card" aria-labelledby="visual-artifacts-heading">
      <div className="card-header">
        <div>
          <h3 id="visual-artifacts-heading" className="card-title">
            Inspection Visual Artifacts & Defect Localization
          </h3>
          <p className="card-subtitle">
            Retrieved via <span className="mono">/inspections/{inspectionId}/overlay</span>{" "}
            with SHA-256 verification.
          </p>
        </div>

        {hasOriginal && orderedArtifacts.length > 1 && selectedType !== "original_image" && (
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setCompareOriginal((prev) => !prev)}
            aria-pressed={compareOriginal}
          >
            <Columns2 size={14} aria-hidden="true" />
            <span>{compareOriginal ? "Single View" : "Side-by-Side Original"}</span>
          </button>
        )}
      </div>

      <div className="artifact-tabs" role="tablist" aria-label="Inspection visual artifacts">
        {orderedArtifacts.map((art) => {
          const meta = formatArtifactMeta(art.artifact_type);
          const isActive = art.artifact_type === selectedType;
          return (
            <button
              key={art.id}
              type="button"
              role="tab"
              aria-selected={isActive}
              className={`artifact-tab ${isActive ? "active" : ""}`}
              onClick={() => setSelectedType(art.artifact_type)}
            >
              {meta.label}
            </button>
          );
        })}
      </div>

      {activeMeta && (
        <p className="form-help" style={{ marginTop: 0, marginBottom: 14 }}>
          {activeMeta.description}
          {selectedArtifact && (
            <span className="mono" style={{ marginLeft: 8 }}>
              ({selectedArtifact.content_type}, {formatBytes(selectedArtifact.size_bytes)}, SHA:{" "}
              {shortSha(selectedArtifact.sha256)})
            </span>
          )}
        </p>
      )}

      <div className="viewer-grid">
        {compareOriginal && hasOriginal && selectedType !== "original_image" && (
          <div className="viewer-panel">
            <div className="viewer-panel-head">
              <span>Original Image (Reference)</span>
              {originalState.image && (
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() =>
                    originalState.image &&
                    setZoomed({
                      title: "Original Image",
                      url: originalState.image.objectUrl,
                    })
                  }
                >
                  <Maximize2 size={13} aria-hidden="true" />
                  Zoom
                </button>
              )}
            </div>
            {originalState.loading && (
              <p className="form-help" style={{ color: "#cbd5e1" }}>
                Loading original image...
              </p>
            )}
            {originalState.error && (
              <ErrorBanner
                title="Original Image Unavailable"
                error={originalState.error}
                onRetry={originalState.retry}
              />
            )}
            {originalState.image && (
              <img
                src={originalState.image.objectUrl}
                alt="Original inspection input"
                className="viewer-img"
              />
            )}
          </div>
        )}

        <div className="viewer-panel">
          <div className="viewer-panel-head">
            <span>{activeMeta?.label ?? "Selected Artifact"}</span>
            {primaryState.image && (
              <button
                type="button"
                className="btn btn-sm"
                onClick={() =>
                  primaryState.image &&
                  setZoomed({
                    title: activeMeta?.label ?? "Inspection Artifact",
                    url: primaryState.image.objectUrl,
                  })
                }
              >
                <Maximize2 size={13} aria-hidden="true" />
                Zoom
              </button>
            )}
          </div>

          {primaryState.loading && (
            <p className="form-help" style={{ color: "#cbd5e1" }}>
              Loading artifact image...
            </p>
          )}
          {primaryState.error && (
            <ErrorBanner
              title="Artifact Retrieval Failed"
              error={primaryState.error}
              onRetry={primaryState.retry}
            />
          )}
          {primaryState.image && (
            <img
              src={primaryState.image.objectUrl}
              alt={activeMeta?.label ?? "Inspection visualization"}
              className="viewer-img"
            />
          )}
        </div>
      </div>

      {zoomed && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label={zoomed.title}
          onClick={() => setZoomed(null)}
        >
          <div className="modal-content" onClick={(e) => e.stopPropagation()}>
            <div className="modal-head">
              <strong>{zoomed.title}</strong>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setZoomed(null)}
                aria-label="Close zoomed preview"
              >
                <X size={14} aria-hidden="true" />
                Close
              </button>
            </div>
            <div className="modal-body">
              <img src={zoomed.url} alt={zoomed.title} />
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
