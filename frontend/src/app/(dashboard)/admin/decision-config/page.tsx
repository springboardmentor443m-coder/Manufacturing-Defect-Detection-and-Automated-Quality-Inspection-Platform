"use client";

import React, { useEffect, useState } from "react";
import ProtectedRoute from "@/components/ProtectedRoute";
import { apiRequest } from "@/lib/api";
import { DecisionConfigOut } from "@/types";
import { AlertCircle, CheckCircle2, RefreshCw, Save, SlidersHorizontal } from "lucide-react";

export default function AdminDecisionConfigPage() {
  const [configObj, setConfigObj] = useState<Record<string, any> | null>(null);
  const [yamlText, setYamlText] = useState<string>("");
  const [editMode, setEditMode] = useState<"structured" | "yaml">("structured");
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);

  const loadConfig = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await apiRequest<DecisionConfigOut>("/quality/config");
      setConfigObj(res.config);
      setYamlText(res.yaml_text);
    } catch (err: any) {
      setError(err?.message || "Failed to load decision configuration");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadConfig();
  }, []);

  const handleSave = async () => {
    setSaving(true);
    setError(null);
    setSuccessMsg(null);
    try {
      const payload =
        editMode === "yaml" ? { yaml_text: yamlText } : { config: configObj };
      const res = await apiRequest<DecisionConfigOut>("/quality/config", {
        method: "PUT",
        body: JSON.stringify(payload),
      });
      setConfigObj(res.config);
      setYamlText(res.yaml_text);
      setSuccessMsg(`Saved configuration v${res.config.config_version} (mode: ${res.config.severity_mode}).`);
    } catch (err: any) {
      setError(err?.message || "Configuration validation failed");
    } finally {
      setSaving(false);
    }
  };

  const updateNested = (section: string, key: string, value: any) => {
    setConfigObj((prev) => {
      if (!prev) return prev;
      return {
        ...prev,
        [section]: {
          ...(prev[section] || {}),
          [key]: value,
        },
      };
    });
  };

  return (
    <ProtectedRoute allowedRoles={["admin"]}>
      <div className="space-y-6">
        <div className="flex items-center gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 px-4 py-2.5 text-xs text-amber-200">
          <AlertCircle className="h-4 w-4 shrink-0 text-amber-400" />
          <span>
            <strong>Model Scope Notice:</strong> Trained and validated on MVTec AD bottle images only. Results on other products or camera setups are not reliable.
          </span>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h1 className="text-2xl font-bold text-white flex items-center gap-2">
              <SlidersHorizontal className="h-6 w-6 text-sky-400" />
              Quality Decision Engine Config (Admin)
            </h1>
            <p className="text-xs text-slate-400 mt-1">
              Edit severity mode, weights, critical zones, defect-type scores, and review triggers. Validated before saving to YAML.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              onClick={loadConfig}
              className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-200 hover:bg-slate-800"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
              Reload
            </button>
            <button
              onClick={handleSave}
              disabled={saving || loading}
              className="flex items-center gap-1.5 rounded-lg bg-sky-600 px-4 py-2 text-xs font-semibold text-white hover:bg-sky-500 disabled:opacity-50"
            >
              <Save className="h-3.5 w-3.5" />
              {saving ? "Validating & Saving..." : "Save Config"}
            </button>
          </div>
        </div>

        {error && (
          <div className="flex items-center gap-2 rounded-lg border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-xs text-rose-300">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {successMsg && (
          <div className="flex items-center gap-2 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-4 py-3 text-xs text-emerald-300">
            <CheckCircle2 className="h-4 w-4 shrink-0" />
            <span>{successMsg}</span>
          </div>
        )}

        <div className="flex gap-2">
          <button
            onClick={() => setEditMode("structured")}
            className={`rounded-lg px-3 py-1.5 text-xs font-medium ${
              editMode === "structured"
                ? "bg-sky-500/20 text-sky-300 border border-sky-500/40"
                : "bg-slate-900 text-slate-400 border border-slate-800"
            }`}
          >
            Structured Editor
          </button>
          <button
            onClick={() => setEditMode("yaml")}
            className={`rounded-lg px-3 py-1.5 text-xs font-medium ${
              editMode === "yaml"
                ? "bg-sky-500/20 text-sky-300 border border-sky-500/40"
                : "bg-slate-900 text-slate-400 border border-slate-800"
            }`}
          >
            Raw YAML Editor
          </button>
        </div>

        {loading || !configObj ? (
          <div className="flex h-48 items-center justify-center">
            <div className="h-8 w-8 animate-spin rounded-full border-4 border-sky-500 border-t-transparent" />
          </div>
        ) : editMode === "yaml" ? (
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
            <textarea
              rows={26}
              value={yamlText}
              onChange={(e) => setYamlText(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 p-4 font-mono text-xs text-slate-100"
            />
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5 text-xs">
            {/* General & Mode */}
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 space-y-4">
              <h2 className="text-sm font-semibold text-white border-b border-slate-800 pb-2">
                Mode &amp; Versioning
              </h2>
              <div className="grid grid-cols-2 gap-3">
                <label className="space-y-1">
                  <span className="text-slate-400">Config Version</span>
                  <input
                    type="text"
                    value={configObj.config_version || ""}
                    onChange={(e) => setConfigObj({ ...configObj, config_version: e.target.value })}
                    className="w-full rounded border border-slate-700 bg-slate-950 px-3 py-1.5 text-white font-mono"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-slate-400">Severity Mode</span>
                  <select
                    value={configObj.severity_mode || "guide_mode"}
                    onChange={(e) => setConfigObj({ ...configObj, severity_mode: e.target.value })}
                    className="w-full rounded border border-slate-700 bg-slate-950 px-3 py-1.5 text-white"
                  >
                    <option value="guide_mode">guide_mode (Size + Location + Type)</option>
                    <option value="pdf_mode">pdf_mode (Includes Confidence)</option>
                  </select>
                </label>
              </div>

              <h3 className="text-xs font-semibold text-sky-300 pt-2">guide_mode Weights (sum = 1.0)</h3>
              <div className="grid grid-cols-3 gap-2">
                {(["size", "location", "defect_type"] as const).map((k) => (
                  <label key={k} className="space-y-1">
                    <span className="text-slate-400">{k}</span>
                    <input
                      type="number"
                      step="0.05"
                      value={configObj.guide_weights?.[k] ?? 0}
                      onChange={(e) => updateNested("guide_weights", k, parseFloat(e.target.value) || 0)}
                      className="w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-white font-mono"
                    />
                  </label>
                ))}
              </div>

              <h3 className="text-xs font-semibold text-sky-300 pt-2">pdf_mode Weights (sum = 1.0)</h3>
              <div className="grid grid-cols-4 gap-2">
                {(["size", "location", "defect_type", "confidence"] as const).map((k) => (
                  <label key={k} className="space-y-1">
                    <span className="text-slate-400">{k}</span>
                    <input
                      type="number"
                      step="0.05"
                      value={configObj.pdf_weights?.[k] ?? 0}
                      onChange={(e) => updateNested("pdf_weights", k, parseFloat(e.target.value) || 0)}
                      className="w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-white font-mono"
                    />
                  </label>
                ))}
              </div>
            </div>

            {/* Severity Levels & Review Triggers */}
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 space-y-4">
              <h2 className="text-sm font-semibold text-white border-b border-slate-800 pb-2">
                Severity Levels &amp; Review Triggers
              </h2>
              <div className="grid grid-cols-3 gap-3">
                {(
                  [
                    { key: "critical_min", label: "Critical Min" },
                    { key: "high_min", label: "High Min" },
                    { key: "medium_min", label: "Medium Min" },
                  ] as const
                ).map((item) => (
                  <label key={item.key} className="space-y-1">
                    <span className="text-slate-400">{item.label}</span>
                    <input
                      type="number"
                      step="1"
                      value={configObj.severity_levels?.[item.key] ?? 0}
                      onChange={(e) => updateNested("severity_levels", item.key, parseFloat(e.target.value) || 0)}
                      className="w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-white font-mono"
                    />
                  </label>
                ))}
              </div>

              <div className="grid grid-cols-2 gap-3 pt-2">
                <label className="space-y-1">
                  <span className="text-slate-400">PatchCore Borderline Margin</span>
                  <input
                    type="number"
                    step="0.5"
                    value={configObj.review_triggers?.patchcore_borderline_margin ?? 4.0}
                    onChange={(e) =>
                      updateNested("review_triggers", "patchcore_borderline_margin", parseFloat(e.target.value) || 0)
                    }
                    className="w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-white font-mono"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-slate-400">Border Margin (px)</span>
                  <input
                    type="number"
                    step="1"
                    value={configObj.review_triggers?.border_margin_px ?? 4}
                    onChange={(e) =>
                      updateNested("review_triggers", "border_margin_px", parseInt(e.target.value, 10) || 0)
                    }
                    className="w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-white font-mono"
                  />
                </label>
              </div>

              <div className="grid grid-cols-2 gap-2 pt-2">
                {(["out_of_domain", "models_disagree", "border_touching", "type_unknown"] as const).map((flag) => (
                  <label key={flag} className="flex items-center gap-2 rounded border border-slate-800 bg-slate-950/60 px-3 py-2 text-slate-300">
                    <input
                      type="checkbox"
                      checked={Boolean(configObj.review_triggers?.[flag])}
                      onChange={(e) => updateNested("review_triggers", flag, e.target.checked)}
                    />
                    <span className="font-mono">{flag}</span>
                  </label>
                ))}
              </div>
            </div>

            {/* Defect Type Lookup */}
            <div className="lg:col-span-2 rounded-xl border border-slate-800 bg-slate-900/60 p-5 space-y-3">
              <h2 className="text-sm font-semibold text-white border-b border-slate-800 pb-2">
                Defect Type Scores (Explicit Assumption — User-Entered Labels Only)
              </h2>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                {Object.entries(configObj.defect_type_scores || {}).map(([dtype, val]) => (
                  <label key={dtype} className="space-y-1">
                    <span className="text-slate-400 font-mono">{dtype}</span>
                    <input
                      type="number"
                      min="0"
                      max="100"
                      step="1"
                      value={Number(val)}
                      onChange={(e) => updateNested("defect_type_scores", dtype, parseFloat(e.target.value) || 0)}
                      className="w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-white font-mono"
                    />
                  </label>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>
    </ProtectedRoute>
  );
}
