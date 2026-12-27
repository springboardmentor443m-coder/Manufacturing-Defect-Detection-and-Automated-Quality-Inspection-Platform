import React, { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  AlertCircle,
  AlertTriangle,
  Cpu,
  ImagePlus,
  Loader2,
  ScanSearch,
  Trash2,
  UploadCloud,
} from "lucide-react";
import { fetchModelsInfo, runInspection } from "../api/client";

const ALLOWED_TYPES = ["image/png", "image/jpeg", "image/bmp", "image/webp"];
const MAX_SIZE_MB = 15;

export default function NewInspectionPage({ onInspectionComplete }) {
  const navigate = useNavigate();
  const fileInputRef = useRef(null);
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [category, setCategory] = useState("bottle");
  const [modelName, setModelName] = useState("patchcore");
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [modelStatus, setModelStatus] = useState({});

  useEffect(() => {
    fetchModelsInfo()
      .then((res) => {
        const map = {};
        (res.models || []).forEach((m) => {
          map[m.id] = m;
        });
        setModelStatus(map);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  const clearSelectedImage = () => {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }
    setFile(null);
    setPreviewUrl("");
    setError("");
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  const handleFileChange = (selected) => {
    setError("");
    if (!selected) return;

    const ext = selected.name.split(".").pop()?.toLowerCase();
    const validExt = ["png", "jpg", "jpeg", "bmp", "webp"].includes(ext);
    if (!ALLOWED_TYPES.includes(selected.type) && !validExt) {
      clearSelectedImage();
      setError(
        "Unsupported file format. Please upload a PNG, JPG, JPEG, BMP, or WEBP image."
      );
      return;
    }

    if (selected.size > MAX_SIZE_MB * 1024 * 1024) {
      clearSelectedImage();
      setError(`Image exceeds maximum size of ${MAX_SIZE_MB} MB.`);
      return;
    }

    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }
    setFile(selected);
    setPreviewUrl(URL.createObjectURL(selected));
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError("");
    if (!file) {
      setError("Please select a product image before starting inspection.");
      return;
    }

    setSubmitting(true);
    try {
      const result = await runInspection({ file, category, modelName });
      if (onInspectionComplete) {
        onInspectionComplete(result);
      }
      navigate(`/results/${result.id}`, { state: { inspection: result } });
    } catch (err) {
      const detail =
        err.response?.data?.detail ||
        "Inspection failed. Ensure the backend is running and model checkpoints are placed in models/bottle/.";
      setError(detail);
    } finally {
      setSubmitting(false);
    }
  };

  const activeCategoryDetail =
    modelStatus[modelName]?.category_details?.[category] ||
    modelStatus[modelName];

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-[#0F172A]">New Inspection</h1>
        <p className="text-sm text-[#64748B] mt-1">
          Upload a product image, select the category and trained model, and run
          automated defect detection.
        </p>
      </div>

      {activeCategoryDetail && !activeCategoryDetail.artifact_available && (
        <div className="rounded-xl bg-[#FFFBEB] border border-[#FDE68A] p-4 flex items-start gap-3 text-xs text-[#92400E]">
          <AlertTriangle className="h-4 w-4 shrink-0 text-[#D97706] mt-0.5" />
          <div>
            <span className="font-semibold">
              {modelStatus[modelName].name} ({category}) checkpoint not found:
            </span>{" "}
            Export the Kaggle checkpoint and place it at{" "}
            <code className="font-mono bg-amber-100 px-1 rounded">
              {activeCategoryDetail.expected_artifact_path}
            </code>{" "}
            before running live inference.
          </div>
        </div>
      )}

      {error && (
        <div className="rounded-xl bg-[#FEF2F2] border border-[#FECACA] p-4 flex items-start gap-3 text-sm text-[#DC2626]">
          <AlertCircle className="h-5 w-5 shrink-0 mt-0.5" />
          <div>{error}</div>
        </div>
      )}

      <form
        onSubmit={handleSubmit}
        className="grid grid-cols-1 lg:grid-cols-5 gap-6"
      >
        {/* Upload & Preview */}
        <div className="lg:col-span-3 vi-card p-6 space-y-4">
          <h2 className="text-base font-semibold text-[#0F172A]">
            1. Product Image
          </h2>

          <label className="flex flex-col items-center justify-center rounded-xl border-2 border-dashed border-[#CBD5E1] hover:border-[#0284C7] bg-[#F0F9FF]/60 hover:bg-[#F0F9FF] p-6 cursor-pointer transition-colors">
            <UploadCloud className="h-9 w-9 text-[#0284C7] mb-2" />
            <span className="text-sm font-medium text-[#1E293B]">
              {previewUrl ? "Click to replace image" : "Click to select an image"}
            </span>
            <span className="text-xs text-[#64748B] mt-1">
              PNG, JPG, JPEG, BMP, WEBP (max {MAX_SIZE_MB} MB)
            </span>
            <input
              ref={fileInputRef}
              type="file"
              accept=".png,.jpg,.jpeg,.bmp,.webp,image/*"
              onChange={(e) => handleFileChange(e.target.files?.[0])}
              className="hidden"
            />
          </label>

          {previewUrl ? (
            <div className="space-y-3">
              <div className="flex items-center justify-between gap-2 text-xs text-[#64748B]">
                <div className="truncate font-medium">
                  Preview: <span className="text-[#1E293B]">{file?.name}</span>{" "}
                  ({((file?.size || 0) / 1024).toFixed(1)} KB)
                </div>
                <button
                  type="button"
                  onClick={clearSelectedImage}
                  disabled={submitting}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-[#FEF2F2] hover:bg-[#FEE2E2] border border-[#FECACA] text-[#DC2626] px-3 py-1.5 text-xs font-semibold transition-colors shrink-0 disabled:opacity-50"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  Remove Image
                </button>
              </div>
              <div className="rounded-xl border border-[#E2E8F0] bg-[#F8FAFC] p-3 flex justify-center">
                <img
                  src={previewUrl}
                  alt="Selected product preview"
                  className="max-h-64 rounded-lg object-contain"
                />
              </div>
            </div>
          ) : (
            <div className="rounded-xl bg-[#F8FAFC] border border-[#E2E8F0] py-10 text-center text-xs text-[#94A3B8]">
              <ImagePlus className="h-6 w-6 mx-auto mb-1.5 text-[#94A3B8]" />
              Image preview will appear here
            </div>
          )}
        </div>

        {/* Configuration */}
        <div className="lg:col-span-2 vi-card p-6 flex flex-col justify-between space-y-6">
          <div className="space-y-5">
            <h2 className="text-base font-semibold text-[#0F172A]">
              2. Inspection Parameters
            </h2>

            <div>
              <label className="block text-sm font-medium text-[#1E293B] mb-1.5">
                Product Category
              </label>
              <select
                value={category}
                onChange={(e) => setCategory(e.target.value)}
                className="vi-input w-full px-3 py-2.5 text-sm"
              >
                <option value="bottle">Bottle (MVTec AD)</option>
                <option value="metal_nut">Metal Nut (MVTec AD)</option>
                <option value="tile">Tile (MVTec AD)</option>
              </select>
            </div>

            <div>
              <label className="block text-sm font-medium text-[#1E293B] mb-2">
                Detection Model
              </label>
              <div className="space-y-2.5">
                <label
                  className={`flex items-start gap-3 rounded-lg border p-3 cursor-pointer transition-colors ${
                    modelName === "patchcore"
                      ? "border-[#0284C7] bg-[#F0F9FF]"
                      : "border-[#E2E8F0] hover:bg-[#F1F5F9]"
                  }`}
                >
                  <input
                    type="radio"
                    name="modelName"
                    value="patchcore"
                    checked={modelName === "patchcore"}
                    onChange={(e) => setModelName(e.target.value)}
                    className="mt-1 accent-[#0284C7]"
                  />
                  <div className="text-xs">
                    <div className="font-semibold text-[#0F172A] flex items-center gap-1.5">
                      <Cpu className="h-3.5 w-3.5 text-[#0284C7]" />
                      PatchCore (Recommended)
                    </div>
                    <p className="text-[#64748B] mt-0.5">
                      Normal-only anomaly detection (Image AUROC 0.9958, FPR 0.0500).
                    </p>
                  </div>
                </label>

                <label
                  className={`flex items-start gap-3 rounded-lg border p-3 cursor-pointer transition-colors ${
                    modelName === "unet"
                      ? "border-[#0284C7] bg-[#F0F9FF]"
                      : "border-[#E2E8F0] hover:bg-[#F1F5F9]"
                  }`}
                >
                  <input
                    type="radio"
                    name="modelName"
                    value="unet"
                    checked={modelName === "unet"}
                    onChange={(e) => setModelName(e.target.value)}
                    className="mt-1 accent-[#0284C7]"
                  />
                  <div className="text-xs">
                    <div className="font-semibold text-[#0F172A]">
                      U-Net Segmentation
                    </div>
                    <p className="text-[#64748B] mt-0.5">
                      Supervised pixel segmentation. Note: high image-level FPR
                      (0.8500) on custom test split.
                    </p>
                  </div>
                </label>
              </div>
            </div>
          </div>

          <button
            type="submit"
            disabled={submitting || !file}
            className="vi-btn-primary w-full inline-flex items-center justify-center gap-2 py-3 text-sm shadow-sm"
          >
            {submitting ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Running Model Inference...
              </>
            ) : (
              <>
                <ScanSearch className="h-4 w-4" />
                Start Inspection
              </>
            )}
          </button>
        </div>
      </form>
    </div>
  );
}
