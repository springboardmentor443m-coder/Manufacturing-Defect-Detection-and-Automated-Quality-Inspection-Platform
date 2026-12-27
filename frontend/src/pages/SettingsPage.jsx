import React, { useEffect, useState } from "react";
import { CheckCircle2, Save } from "lucide-react";
import { fetchQualityRules, updateQualityRules } from "../api/client";

export default function SettingsPage() {
  const [rules, setRules] = useState(null);
  const [saving, setSaving] = useState(false);
  const [savedMsg, setSavedMsg] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    fetchQualityRules()
      .then(setRules)
      .catch(() => setError("Unable to load quality-control rule settings."));
  }, []);

  const handleSave = async (e) => {
    e.preventDefault();
    setSaving(true);
    setSavedMsg("");
    setError("");
    try {
      const updated = await updateQualityRules(rules);
      setRules(updated);
      setSavedMsg("Quality-control rules saved.");
    } catch (err) {
      setError(err.response?.data?.detail || "Failed to update rules.");
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="max-w-3xl space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-[#0F172A]">Settings</h1>
        <p className="text-sm text-[#64748B] mt-1">
          Configure quality-control decision thresholds and review application
          metadata.
        </p>
      </div>

      <div className="vi-card p-6 space-y-3 text-sm">
        <h2 className="text-base font-semibold text-[#0F172A]">
          Application Information
        </h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-[#64748B]">
          <div>
            <span className="font-medium text-[#0F172A]">Application:</span>{" "}
            VisionInspect AI (v0.1.0)
          </div>
          <div>
            <span className="font-medium text-[#0F172A]">Supported Categories:</span>{" "}
            Bottle, Metal Nut, Tile (MVTec AD)
          </div>
          <div>
            <span className="font-medium text-[#0F172A]">Models:</span>{" "}
            PatchCore, U-Net
          </div>
          <div>
            <span className="font-medium text-[#0F172A]">Scope:</span> Academic
            Research Prototype
          </div>
        </div>
      </div>

      {rules && (
        <form
          onSubmit={handleSave}
          className="vi-card p-6 space-y-5"
        >
          <h2 className="text-base font-semibold text-[#0F172A]">
            Quality-Control Rule Configuration
          </h2>

          {error && (
            <div className="rounded-lg bg-[#FEF2F2] border border-[#FECACA] p-3 text-sm text-[#DC2626]">
              {error}
            </div>
          )}
          {savedMsg && (
            <div className="rounded-lg bg-[#ECFDF5] border border-[#A7F3D0] p-3 text-sm text-[#059669] flex items-center gap-2">
              <CheckCircle2 className="h-4 w-4" />
              {savedMsg}
            </div>
          )}

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-sm">
            <div>
              <label className="block font-medium text-[#1E293B] mb-1">
                Review Max Defect Area (%)
              </label>
              <input
                type="number"
                step="0.1"
                min="0"
                max="100"
                value={rules.review_max_area_pct}
                onChange={(e) =>
                  setRules({
                    ...rules,
                    review_max_area_pct: Number(e.target.value),
                  })
                }
                className="vi-input w-full px-3 py-2"
              />
            </div>

            <div>
              <label className="block font-medium text-[#1E293B] mb-1">
                Rework Max Defect Area (%)
              </label>
              <input
                type="number"
                step="0.1"
                min="0"
                max="100"
                value={rules.rework_max_area_pct}
                onChange={(e) =>
                  setRules({
                    ...rules,
                    rework_max_area_pct: Number(e.target.value),
                  })
                }
                className="vi-input w-full px-3 py-2"
              />
            </div>

            <div>
              <label className="block font-medium text-[#1E293B] mb-1">
                Min Defect Pixels for Auto Rework/Reject
              </label>
              <input
                type="number"
                min="1"
                value={rules.min_defect_pixels_for_auto_reject}
                onChange={(e) =>
                  setRules({
                    ...rules,
                    min_defect_pixels_for_auto_reject: Number(e.target.value),
                  })
                }
                className="vi-input w-full px-3 py-2"
              />
            </div>

            <div>
              <label className="block font-medium text-[#1E293B] mb-1">
                Reject Min Regions
              </label>
              <input
                type="number"
                min="1"
                value={rules.reject_min_regions}
                onChange={(e) =>
                  setRules({
                    ...rules,
                    reject_min_regions: Number(e.target.value),
                  })
                }
                className="vi-input w-full px-3 py-2"
              />
            </div>
          </div>

          <label className="flex items-center gap-2.5 text-sm text-[#1E293B] cursor-pointer">
            <input
              type="checkbox"
              checked={rules.unet_conservative_review}
              onChange={(e) =>
                setRules({
                  ...rules,
                  unet_conservative_review: e.target.checked,
                })
              }
              className="accent-[#0284C7] rounded"
            />
            <span>
              Enable conservative REVIEW routing for U-Net (recommended due to
              0.8500 image-level FPR)
            </span>
          </label>

          <button
            type="submit"
            disabled={saving}
            className="vi-btn-primary inline-flex items-center gap-2 px-4 py-2.5 text-sm"
          >
            <Save className="h-4 w-4" />
            {saving ? "Saving..." : "Save Rules"}
          </button>
        </form>
      )}
    </div>
  );
}
