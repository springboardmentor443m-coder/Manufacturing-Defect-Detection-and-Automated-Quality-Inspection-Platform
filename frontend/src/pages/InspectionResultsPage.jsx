import React, { useEffect, useState } from "react";
import { Link, useLocation, useParams } from "react-router-dom";
import {
  Download,
  FileJson,
  ScanSearch,
} from "lucide-react";
import DecisionBadge from "../components/DecisionBadge";
import {
  API_BASE_URL,
  fetchInspectionById,
  fetchInspections,
  fetchModelsInfo,
  getArtifactUrl,
} from "../api/client";

function getRegionPresentation(inspection) {
  const decision = (inspection.decision || "").toUpperCase();
  const category = (inspection.category || "").toLowerCase();
  const modelName = (inspection.model_name || "").toLowerCase();
  const count = inspection.region_count ?? 0;
  const hasPixels = (inspection.defect_area_px ?? 0) > 0 || count > 0;

  if (category === "metal_nut" && modelName === "unet" && decision === "PASS" && hasPixels) {
    return {
      heading: `Pixel-Level Anomaly Candidates (${count})`,
      areaPxLabel: "Candidate Pixel Coverage (Pixels)",
      areaPctLabel: "Candidate Pixel Coverage (%)",
      note: "Minor pixel-level responses are within the validated normal-noise tolerance and are not considered actionable defects.",
    };
  }
  if (decision === "REJECT") {
    return {
      heading: `Detected Defect Regions (${count})`,
      areaPxLabel: "Defect Area (Pixels)",
      areaPctLabel: "Defect Area (%)",
      note: "",
    };
  }
  if (decision === "REVIEW") {
    return {
      heading: `Regions Requiring Review (${count})`,
      areaPxLabel: "Defect Area (Pixels)",
      areaPctLabel: "Defect Area (%)",
      note: "Image-level and pixel-level evidence requires manual inspection.",
    };
  }
  return {
    heading: `Detected Regions (${count})`,
    areaPxLabel: "Defect Area (Pixels)",
    areaPctLabel: "Defect Area (%)",
    note: "",
  };
}

function buildDecisionExplanation(inspection, imageThreshold, pixelThreshold) {
  const decision = (inspection.decision || "").toUpperCase();
  const score = inspection.anomaly_score;
  const px = inspection.defect_area_px;
  const pct = inspection.defect_area_pct;
  const regions = inspection.region_count;

  const hasImgThresh = typeof imageThreshold === "number";
  const hasPxThresh = typeof pixelThreshold === "number";
  const imgThreshLabel = hasImgThresh ? imageThreshold.toFixed(4) : "N/A";
  const pxThreshLabel = hasPxThresh ? pixelThreshold.toFixed(4) : "N/A";

  if (decision === "PASS") {
    if (hasImgThresh && px > 0) {
      return `The image anomaly score (${score.toFixed(4)}) is below the image-level threshold (${imgThreshLabel}). Minor pixel-level responses (${px} px, ${pct.toFixed(2)}% above pixel threshold ${pxThreshLabel}) are within expected sub-threshold localization noise.`;
    }
    return hasImgThresh
      ? `Both the image anomaly score (${score.toFixed(4)} < ${imgThreshLabel}) and the pixel-level mask (${px} px above pixel threshold ${pxThreshLabel}) are within normal limits.`
      : `No defective pixels (${px} px) exceeded the pixel-level threshold (${pxThreshLabel}).`;
  }

  if (decision === "REVIEW") {
    if (hasImgThresh && score < imageThreshold && px > 0) {
      return `The image anomaly score (${score.toFixed(4)}) is below the image-level threshold (${imgThreshLabel}), while ${px} pixel(s) exceeded the pixel-level threshold (${pxThreshLabel}). Because the image-level and pixel-level signals disagree, this inspection is routed to REVIEW for manual verification.`;
    }
    if (hasImgThresh && score >= imageThreshold && px === 0) {
      return `The image anomaly score (${score.toFixed(4)}) meets or exceeds the image-level threshold (${imgThreshLabel}), while 0 pixels exceeded the pixel-level threshold (${pxThreshLabel}). Because the signals disagree, this inspection is routed to REVIEW.`;
    }
    return `Anomalous pixels (${px} px, ${pct.toFixed(2)}% across ${regions} region(s)) fall within the manual review range or conservative model review policy.`;
  }

  if (decision === "REWORK") {
    return `The image anomaly score (${score.toFixed(4)}) and pixel-level mask (${px} px, ${pct.toFixed(2)}% above pixel threshold ${pxThreshLabel}) both indicate a moderate localized defect within the configurable REWORK range.`;
  }

  if (decision === "REJECT") {
    return `The image anomaly score (${score.toFixed(4)}) and pixel-level mask (${px} px, ${pct.toFixed(2)}% across ${regions} region(s) above pixel threshold ${pxThreshLabel}) exceed the configured rework limits, triggering REJECT.`;
  }

  return inspection.decision_reason || "";
}

export default function InspectionResultsPage({ latestInspection }) {
  const { id } = useParams();
  const location = useLocation();
  const [inspection, setInspection] = useState(
    location.state?.inspection || latestInspection || null
  );
  const [loading, setLoading] = useState(!inspection || (id && inspection.id !== id));
  const [error, setError] = useState("");
  const [modelsMap, setModelsMap] = useState({});

  useEffect(() => {
    let active = true;
    fetchModelsInfo()
      .then((res) => {
        if (!active) return;
        const map = {};
        (res?.models || []).forEach((m) => {
          map[m.id.toLowerCase()] = m;
        });
        setModelsMap(map);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    let active = true;
    async function load() {
      setLoading(true);
      setError("");
      try {
        if (id) {
          const data = await fetchInspectionById(id);
          if (active) setInspection(data);
        } else if (!inspection) {
          const list = await fetchInspections({ page: 1, page_size: 1 });
          if (active) setInspection(list.items?.[0] || null);
        }
      } catch (err) {
        if (active) {
          setError(
            err.response?.data?.detail || "Unable to load inspection results."
          );
        }
      } finally {
        if (active) setLoading(false);
      }
    }
    load();
    return () => {
      active = false;
    };
  }, [id]);

  if (loading) {
    return (
      <div className="vi-card p-8 text-center text-sm text-[#64748B]">
        Loading inspection report...
      </div>
    );
  }

  if (error) {
    return (
      <div className="rounded-xl bg-[#FEF2F2] border border-[#FECACA] p-5 text-sm text-[#DC2626]">
        {error}
      </div>
    );
  }

  if (!inspection) {
    return (
      <div className="vi-card border-dashed p-10 text-center space-y-3">
        <ScanSearch className="h-10 w-10 text-[#94A3B8] mx-auto" />
        <h2 className="text-lg font-semibold text-[#0F172A]">
          No Inspection Selected
        </h2>
        <p className="text-sm text-[#64748B]">
          Run a new inspection or choose a record from Inspection History.
        </p>
        <Link
          to="/inspect"
          className="vi-btn-primary inline-flex items-center gap-2 px-4 py-2 text-sm"
        >
          New Inspection
        </Link>
      </div>
    );
  }

  const modelInfo = modelsMap[(inspection.model_name || "").toLowerCase()];
  const categoryKey = (inspection.category || "bottle").toLowerCase();
  const categoryThresholds =
    modelInfo?.category_details?.[categoryKey]?.validated_thresholds ||
    modelInfo?.validated_thresholds;
  const imageThreshold = categoryThresholds?.image_threshold;
  const pixelThreshold = categoryThresholds?.pixel_threshold;
  const categoryLabel =
    modelInfo?.category_details?.[categoryKey]?.display_name ||
    inspection.category.replace(/_/g, " ");
  const decisionExplanation = buildDecisionExplanation(
    inspection,
    imageThreshold,
    pixelThreshold
  );
  const regionPresentation = getRegionPresentation(inspection);

  const visualPanels = [
    { title: "Original Image", url: getArtifactUrl(inspection.original_image_url) },
    { title: "Defect Heatmap", url: getArtifactUrl(inspection.heatmap_url) },
    { title: "Predicted Binary Mask", url: getArtifactUrl(inspection.mask_url) },
    { title: "Defect Overlay", url: getArtifactUrl(inspection.overlay_url) },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <div className="flex items-center gap-3">
            <h1 className="text-2xl font-bold text-[#0F172A]">
              Inspection Report
            </h1>
            <DecisionBadge decision={inspection.decision} />
          </div>
          <p className="text-sm text-[#64748B] mt-1">
            ID: <span className="font-mono text-[#1E293B]">{inspection.id}</span> &bull;{" "}
            {new Date(inspection.created_at).toLocaleString()}
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          <a
            href={`${API_BASE_URL}/inspections/${inspection.id}/report?format=html`}
            target="_blank"
            rel="noreferrer"
            className="vi-btn-primary inline-flex items-center gap-2 px-3.5 py-2 text-xs"
          >
            <Download className="h-4 w-4" />
            Download HTML Report
          </a>
          <a
            href={`${API_BASE_URL}/inspections/${inspection.id}/report?format=json`}
            target="_blank"
            rel="noreferrer"
            className="vi-btn-secondary inline-flex items-center gap-2 px-3.5 py-2 text-xs"
          >
            <FileJson className="h-4 w-4" />
            View JSON
          </a>
        </div>
      </div>

      {/* Decision Banner */}
      <div className="vi-card p-5 space-y-3">
        <div className="text-xs font-semibold uppercase tracking-wider text-[#64748B]">
          Quality-Control Recommendation
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <DecisionBadge decision={inspection.decision} />
          <span className="text-sm font-medium text-[#0F172A]">
            {inspection.decision_reason}
          </span>
        </div>
        <p className="text-xs text-[#64748B] leading-relaxed">
          {decisionExplanation}
        </p>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 pt-1">
          <div className="rounded-lg bg-[#F8FAFC] border border-[#E2E8F0] px-3 py-2">
            <div className="text-[11px] font-medium text-[#64748B]">
              Image Anomaly Score
            </div>
            <div className="text-sm font-bold font-mono text-[#0F172A] mt-0.5">
              {inspection.anomaly_score.toFixed(4)}
            </div>
          </div>
          <div className="rounded-lg bg-[#F8FAFC] border border-[#E2E8F0] px-3 py-2">
            <div className="text-[11px] font-medium text-[#64748B]">
              Image-Level Threshold
            </div>
            <div className="text-sm font-bold font-mono text-[#0F172A] mt-0.5">
              {typeof imageThreshold === "number"
                ? imageThreshold.toFixed(4)
                : "N/A (pixel-only)"}
            </div>
          </div>
          <div className="rounded-lg bg-[#F8FAFC] border border-[#E2E8F0] px-3 py-2">
            <div className="text-[11px] font-medium text-[#64748B]">
              Pixel-Level Threshold
            </div>
            <div className="text-sm font-bold font-mono text-[#0F172A] mt-0.5">
              {typeof pixelThreshold === "number"
                ? pixelThreshold.toFixed(4)
                : "N/A"}
            </div>
          </div>
        </div>
      </div>

      {/* 4 Visual Panels */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {visualPanels.map((panel) => (
          <div
            key={panel.title}
            className="vi-card vi-card-hover p-3 space-y-2"
          >
            <div className="text-xs font-semibold text-[#1E293B]">
              {panel.title}
            </div>
            <div className="aspect-square rounded-lg bg-[#F8FAFC] border border-[#F1F5F9] overflow-hidden flex items-center justify-center">
              <img
                src={panel.url}
                alt={panel.title}
                className="w-full h-full object-contain"
              />
            </div>
          </div>
        ))}
      </div>

      {/* Metrics & Bounding Boxes */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="vi-card p-5">
          <h2 className="text-base font-semibold text-[#0F172A] mb-4">
            Measurements & Model Metadata
          </h2>
          <dl className="grid grid-cols-2 gap-4 text-sm">
            <div>
              <dt className="text-[#64748B]">Product Category</dt>
              <dd className="font-semibold text-[#0F172A] capitalize">
                {categoryLabel}
              </dd>
            </div>
            <div>
              <dt className="text-[#64748B]">Model & Version</dt>
              <dd className="font-semibold text-[#0F172A]">
                {inspection.model_name.toUpperCase()} ({inspection.model_version})
              </dd>
            </div>
            <div>
              <dt className="text-[#64748B]">Image Anomaly Score</dt>
              <dd className="font-semibold text-[#0F172A] font-mono">
                {inspection.anomaly_score.toFixed(4)}
              </dd>
            </div>
            <div>
              <dt className="text-[#64748B]">Image / Pixel Thresholds</dt>
              <dd className="font-semibold text-[#0F172A] font-mono text-xs mt-0.5">
                {typeof imageThreshold === "number"
                  ? imageThreshold.toFixed(4)
                  : "N/A"}{" "}
                /{" "}
                {typeof pixelThreshold === "number"
                  ? pixelThreshold.toFixed(4)
                  : "N/A"}
              </dd>
            </div>
            <div>
              <dt className="text-[#64748B]">Processing Time</dt>
              <dd className="font-semibold text-[#0F172A]">
                {inspection.inference_time_ms.toFixed(2)} ms
              </dd>
            </div>
            <div>
              <dt className="text-[#64748B]">{regionPresentation.areaPxLabel}</dt>
              <dd className="font-semibold text-[#0F172A]">
                {inspection.defect_area_px} px
              </dd>
            </div>
            <div>
              <dt className="text-[#64748B]">{regionPresentation.areaPctLabel}</dt>
              <dd className="font-semibold text-[#0F172A]">
                {inspection.defect_area_pct.toFixed(2)}%
              </dd>
            </div>
          </dl>
        </div>

        <div className="vi-card p-5">
          <h2 className="text-base font-semibold text-[#0F172A] mb-3">
            {regionPresentation.heading}
          </h2>
          {regionPresentation.note && (
            <div className="mb-3 rounded-lg bg-[#EFF6FF] border border-[#BFDBFE] px-3 py-2 text-xs text-[#0369A1]">
              {regionPresentation.note}
            </div>
          )}
          {inspection.bounding_boxes?.length ? (
            <div className="overflow-x-auto">
              <table className="w-full text-sm text-left">
                <thead className="text-xs text-[#64748B] border-b border-[#E2E8F0]">
                  <tr>
                    <th className="py-2">#</th>
                    <th className="py-2">Origin (x, y)</th>
                    <th className="py-2">Bounding Box</th>
                    <th className="py-2">Area</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#F1F5F9]">
                  {inspection.bounding_boxes.map((box, idx) => (
                    <tr key={idx} className="hover:bg-[#F1F5F9]/60">
                      <td className="py-2 font-medium text-[#0F172A]">{idx + 1}</td>
                      <td className="py-2 font-mono text-xs text-[#1E293B]">
                        ({box.x}, {box.y})
                      </td>
                      <td className="py-2 font-mono text-xs text-[#1E293B]">
                        {box.width} x {box.height} px
                      </td>
                      <td className="py-2 text-[#1E293B]">{box.area_px} px</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="text-sm text-[#64748B]">
              No anomalous regions detected above threshold.
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
