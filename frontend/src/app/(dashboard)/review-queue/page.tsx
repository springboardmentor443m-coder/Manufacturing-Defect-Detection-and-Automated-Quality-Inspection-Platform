"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import ProtectedRoute from "@/components/ProtectedRoute";
import { useAuth } from "@/context/AuthContext";
import { apiRequest, getImageUrl } from "@/lib/api";
import { Inspection, ReviewQueueResponse } from "@/types";
import {
  AlertCircle,
  CheckCircle2,
  ClipboardCheck,
  ExternalLink,
  RefreshCw,
  ShieldAlert,
} from "lucide-react";

type OverlayChoice = "combined" | "unet" | "patchcore" | "original";

export default function ReviewQueuePage() {
  const { user } = useAuth();
  const [items, setItems] = useState<Inspection[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);

  const [overlayChoices, setOverlayChoices] = useState<Record<number, OverlayChoice>>({});
  const [comments, setComments] = useState<Record<number, string>>({});
  const [decisions, setDecisions] = useState<Record<number, "PASS" | "REWORK" | "REVIEW" | "REJECT">>({});
  const [submittingId, setSubmittingId] = useState<number | null>(null);

  const loadQueue = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await apiRequest<ReviewQueueResponse>("/quality/review-queue");
      setItems(res.items);
      setTotal(res.total);
    } catch (err: any) {
      setError(err?.message || "Failed to load review queue");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadQueue();
  }, []);

  const handleAction = async (
    insp: Inspection,
    action: "confirm" | "override" | "resolve",
    overrideDecision?: "PASS" | "REWORK" | "REVIEW" | "REJECT"
  ) => {
    const comment = (comments[insp.id] || "").trim();
    if (comment.length < 3) {
      setError(`Inspection #${insp.id}: please enter a mandatory comment (at least 3 characters).`);
      return;
    }

    const baseDec =
      insp.quality_decision?.base_candidate === "FAIL"
        ? insp.severity_level === "Critical"
          ? "REJECT"
          : insp.severity_level === "High"
          ? "REWORK"
          : "REVIEW"
        : insp.ml_analysis?.decision_raw === "PASS"
        ? "PASS"
        : "REVIEW";

    const chosenDecision =
      overrideDecision || decisions[insp.id] || (action === "confirm" ? baseDec : "PASS");

    setSubmittingId(insp.id);
    setError(null);
    setSuccessMsg(null);
    try {
      await apiRequest(`/quality/inspections/${insp.id}/review`, {
        method: "POST",
        body: JSON.stringify({
          action,
          decision: chosenDecision,
          comment,
        }),
      });
      setSuccessMsg(`Inspection #${insp.id} reviewed (${action} -> ${chosenDecision}).`);
      await loadQueue();
    } catch (err: any) {
      setError(err?.message || "Review submission failed");
    } finally {
      setSubmittingId(null);
    }
  };

  const canResolve = user?.role === "supervisor" || user?.role === "admin";

  return (
    <ProtectedRoute allowedRoles={["quality_engineer", "supervisor", "admin"]}>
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
              <ClipboardCheck className="h-6 w-6 text-indigo-400" />
              Manual Review Queue
            </h1>
            <p className="text-xs text-slate-400 mt-1">
              Inspections routed for operator/supervisor verification ({total} pending review).
            </p>
          </div>
          <button
            onClick={loadQueue}
            className="flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800 transition"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh Queue
          </button>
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

        {loading ? (
          <div className="flex h-48 items-center justify-center">
            <div className="h-8 w-8 animate-spin rounded-full border-4 border-sky-500 border-t-transparent" />
          </div>
        ) : items.length === 0 ? (
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-10 text-center space-y-2">
            <CheckCircle2 className="h-10 w-10 text-emerald-400 mx-auto" />
            <h2 className="text-sm font-semibold text-white">Review queue is empty</h2>
            <p className="text-xs text-slate-400">All analyzed bottle inspections currently have a resolved disposition.</p>
          </div>
        ) : (
          <div className="space-y-5">
            {items.map((insp) => {
              const mode = overlayChoices[insp.id] || "combined";
              const ov = insp.ml_analysis?.overlays;
              const imgUrl =
                mode === "original"
                  ? getImageUrl(insp.image_url || insp.image_path)
                  : mode === "unet"
                  ? getImageUrl(ov?.unet_mask_url)
                  : mode === "patchcore"
                  ? getImageUrl(ov?.patchcore_heatmap_url)
                  : getImageUrl(ov?.combined_url) || getImageUrl(insp.image_url || insp.image_path);

              const qd = insp.quality_decision;

              return (
                <div
                  key={insp.id}
                  className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-4"
                >
                  {insp.ml_analysis?.out_of_domain && (
                    <div className="flex items-center gap-2 rounded-lg border border-rose-500/40 bg-rose-500/15 px-3 py-2 text-xs text-rose-200">
                      <ShieldAlert className="h-4 w-4 shrink-0 text-rose-400" />
                      <span>
                        <strong>Out-of-Domain Warning:</strong> {insp.ml_analysis.out_of_domain_warning}
                      </span>
                    </div>
                  )}

                  <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
                    {/* Image + Overlay Switcher */}
                    <div className="lg:col-span-4 space-y-2">
                      <div className="rounded-lg border border-slate-800 bg-slate-950 h-60 flex items-center justify-center overflow-hidden">
                        {imgUrl ? (
                          <img src={imgUrl} alt={insp.original_filename || `Inspection ${insp.id}`} className="max-h-full w-auto object-contain" />
                        ) : (
                          <span className="text-xs text-slate-500">No image</span>
                        )}
                      </div>
                      <div className="grid grid-cols-4 gap-1 text-[10px]">
                        {(
                          [
                            { id: "combined", label: "Combined" },
                            { id: "unet", label: "U-Net" },
                            { id: "patchcore", label: "PatchCore" },
                            { id: "original", label: "Original" },
                          ] as const
                        ).map((tab) => (
                          <button
                            key={tab.id}
                            type="button"
                            onClick={() => setOverlayChoices((p) => ({ ...p, [insp.id]: tab.id }))}
                            className={`rounded px-1.5 py-1 font-medium transition ${
                              mode === tab.id
                                ? "bg-sky-500/20 text-sky-300 border border-sky-500/40"
                                : "bg-slate-800 text-slate-400 hover:text-white"
                            }`}
                          >
                            {tab.label}
                          </button>
                        ))}
                      </div>
                    </div>

                    {/* Details + Reasons + Review Form */}
                    <div className="lg:col-span-8 flex flex-col justify-between space-y-3 text-xs">
                      <div className="space-y-2">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex items-center gap-2">
                            <span className="font-mono font-bold text-white text-sm">
                              #{insp.id} — {insp.original_filename || "bottle.png"}
                            </span>
                            <Link
                              href={`/inspections/${insp.id}`}
                              className="inline-flex items-center gap-1 text-sky-400 hover:underline text-[11px]"
                            >
                              Detail <ExternalLink className="h-3 w-3" />
                            </Link>
                          </div>
                          <div className="flex items-center gap-2">
                            <span className="rounded-full bg-slate-800 border border-slate-700 px-2.5 py-0.5 font-mono text-[11px] text-slate-300">
                              {qd?.severity_mode || insp.severity_mode || "guide_mode"} • v{qd?.config_version || insp.decision_config_version || "1.0.0"}
                            </span>
                            <span className="rounded-full bg-indigo-500/20 border border-indigo-500/40 px-2.5 py-0.5 font-bold text-indigo-300">
                              Severity: {insp.overall_severity?.toFixed(1) ?? "0.0"} ({qd?.severity_level || insp.severity_level || "—"})
                            </span>
                          </div>
                        </div>

                        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 font-mono text-[11px]">
                          <div className="rounded bg-slate-950/60 border border-slate-800 p-2">
                            <div className="text-slate-500">PatchCore</div>
                            <div className="text-white font-semibold">
                              {insp.ml_analysis?.patchcore_score?.toFixed(2) ?? "—"} ({insp.ml_analysis?.patchcore_flag ? "FLAG" : "OK"})
                            </div>
                          </div>
                          <div className="rounded bg-slate-950/60 border border-slate-800 p-2">
                            <div className="text-slate-500">U-Net Prob</div>
                            <div className="text-white font-semibold">
                              {insp.ml_analysis?.unet_max_prob?.toFixed(3) ?? "—"} ({insp.ml_analysis?.unet_flag ? "FLAG" : "OK"})
                            </div>
                          </div>
                          <div className="rounded bg-slate-950/60 border border-slate-800 p-2">
                            <div className="text-slate-500">Mask Area</div>
                            <div className="text-white font-semibold">
                              {insp.ml_analysis?.mask_area_px ?? 0} px ({insp.ml_analysis?.mask_area_percent?.toFixed(2) ?? "0"}%)
                            </div>
                          </div>
                          <div className="rounded bg-slate-950/60 border border-slate-800 p-2">
                            <div className="text-slate-500">Defect Label</div>
                            <div className="text-white font-semibold">
                              {qd?.resolved_defect_type || insp.ground_truth_defect_type || "type unknown"}
                            </div>
                          </div>
                        </div>

                        {qd?.reasons && qd.reasons.length > 0 && (
                          <div className="rounded-lg border border-slate-800 bg-slate-950/50 p-2.5 space-y-1">
                            <div className="text-[11px] font-semibold text-amber-300">
                              Reasons &amp; Review Triggers ({qd.review_triggers.join(", ") || "severity rule"})
                            </div>
                            <ul className="list-disc pl-4 space-y-0.5 text-slate-300 text-[11px]">
                              {qd.reasons.map((r, i) => (
                                <li key={i}>{r}</li>
                              ))}
                            </ul>
                          </div>
                        )}
                      </div>

                      {/* Inline Confirm / Override / Resolve Controls */}
                      <div className="rounded-lg border border-slate-800 bg-slate-950/40 p-3 space-y-2">
                        <textarea
                          rows={2}
                          placeholder="Mandatory disposition comment (required for audit log)..."
                          value={comments[insp.id] || ""}
                          onChange={(e) => setComments((p) => ({ ...p, [insp.id]: e.target.value }))}
                          className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-white placeholder-slate-500"
                        />
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex items-center gap-2">
                            <span className="text-slate-400">Override Target:</span>
                            <select
                              value={decisions[insp.id] || "PASS"}
                              onChange={(e) =>
                                setDecisions((p) => ({ ...p, [insp.id]: e.target.value as any }))
                              }
                              className="rounded border border-slate-700 bg-slate-900 px-2 py-1 text-white"
                            >
                              <option value="PASS">PASS</option>
                              <option value="REWORK">REWORK</option>
                              <option value="REJECT">REJECT</option>
                            </select>
                          </div>
                          <div className="flex flex-wrap items-center gap-2">
                            <button
                              type="button"
                              disabled={submittingId === insp.id}
                              onClick={() => handleAction(insp, "confirm")}
                              className="rounded-lg border border-sky-500/40 bg-sky-500/15 px-3 py-1.5 font-semibold text-sky-300 hover:bg-sky-500/25 disabled:opacity-50"
                            >
                              Confirm Candidate
                            </button>
                            <button
                              type="button"
                              disabled={submittingId === insp.id}
                              onClick={() => handleAction(insp, "override", decisions[insp.id] || "PASS")}
                              className="rounded-lg bg-indigo-600 px-3 py-1.5 font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
                            >
                              Override Decision
                            </button>
                            {canResolve && (
                              <button
                                type="button"
                                disabled={submittingId === insp.id}
                                onClick={() => handleAction(insp, "resolve", decisions[insp.id] || "PASS")}
                                className="rounded-lg bg-amber-600 px-3 py-1.5 font-semibold text-white hover:bg-amber-500 disabled:opacity-50"
                              >
                                Resolve Disagreement
                              </button>
                            )}
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </ProtectedRoute>
  );
}
