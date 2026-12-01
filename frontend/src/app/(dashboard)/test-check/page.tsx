"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import ProtectedRoute from "@/components/ProtectedRoute";
import { apiRequest, apiUpload } from "@/lib/api";
import { BatchAnalyzeResponse, BatchUploadResponse, Inspection, Product } from "@/types";
import {
  AlertCircle,
  CheckCircle2,
  Download,
  FlaskConical,
  Play,
  Upload,
} from "lucide-react";

interface LabelMapEntry {
  label: "normal" | "defective";
  defect_type?: string;
}

export default function TestCheckPage() {
  const [products, setProducts] = useState<Product[]>([]);
  const [selectedProductId, setSelectedProductId] = useState<number>(0);
  const [files, setFiles] = useState<File[]>([]);
  const [labelsMap, setLabelsMap] = useState<Record<string, LabelMapEntry>>({});
  const [csvName, setCsvName] = useState<string | null>(null);

  const [running, setRunning] = useState(false);
  const [progressText, setProgressText] = useState<string>("");
  const [progressPct, setProgressPct] = useState<number>(0);
  const [error, setError] = useState<string | null>(null);
  const [results, setResults] = useState<Inspection[]>([]);

  useEffect(() => {
    apiRequest<Product[]>("/products")
      .then((data) => {
        setProducts(data);
        const bottle = data.find((p) => p.sku.toLowerCase().includes("bottle")) || data[0];
        if (bottle) setSelectedProductId(bottle.id);
      })
      .catch(() => {});
  }, []);

  const handleCsvUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    setCsvName(f.name);
    const text = await f.text();
    const lines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
    if (lines.length < 2) return;

    const headers = lines[0].split(",").map((h) => h.trim().toLowerCase());
    const fnameIdx = headers.findIndex((h) => ["filename", "file", "image_path", "path"].includes(h));
    const lblIdx = headers.findIndex((h) => ["label", "true_label", "is_anomaly"].includes(h));
    const dtIdx = headers.findIndex((h) => ["defect_type", "type"].includes(h));

    const map: Record<string, LabelMapEntry> = {};
    for (let i = 1; i < lines.length; i++) {
      const cols = lines[i].split(",").map((c) => c.trim());
      if (fnameIdx < 0 || lblIdx < 0 || !cols[fnameIdx]) continue;
      const rawPath = cols[fnameIdx].replace(/\\/g, "/");
      const base = rawPath.split("/").pop() || rawPath;
      const rawLbl = (cols[lblIdx] || "").toLowerCase();
      const isDef = rawLbl === "1" || rawLbl === "defective" || rawLbl === "anomaly" || rawLbl === "fail" || rawLbl === "true";
      const label: "normal" | "defective" = isDef ? "defective" : "normal";
      const dt = dtIdx >= 0 ? cols[dtIdx] : undefined;
      map[base] = { label, defect_type: dt };
      map[rawPath] = { label, defect_type: dt };
    }
    setLabelsMap(map);
  };

  const handleRunTestCheck = async () => {
    if (files.length === 0 || selectedProductId === 0) return;
    setRunning(true);
    setError(null);
    setResults([]);
    setProgressPct(10);
    setProgressText(`Uploading ${files.length} images...`);

    try {
      const formData = new FormData();
      formData.append("product_id", String(selectedProductId));
      if (Object.keys(labelsMap).length > 0) {
        formData.append("labels_json", JSON.stringify(labelsMap));
      }
      files.forEach((f) => formData.append("files", f));

      const uploadRes = await apiUpload<BatchUploadResponse>("/inspections/upload/batch", formData);
      if (uploadRes.inspections.length === 0) {
        throw new Error("No valid images were uploaded.");
      }

      const ids = uploadRes.inspections.map((ins) => ins.id);
      const analyzed: Inspection[] = [];
      const chunkSize = 8;

      for (let i = 0; i < ids.length; i += chunkSize) {
        const chunk = ids.slice(i, i + chunkSize);
        setProgressText(`Analyzing images ${i + 1}–${Math.min(i + chunkSize, ids.length)} of ${ids.length}...`);
        const batchRes = await apiRequest<BatchAnalyzeResponse>("/inspections/analyze/batch", {
          method: "POST",
          body: JSON.stringify({ inspection_ids: chunk }),
        });
        analyzed.push(...batchRes.inspections);
        setProgressPct(Math.round(20 + (80 * Math.min(i + chunkSize, ids.length)) / ids.length));
      }

      setResults(analyzed);
      setProgressText(`Completed analysis of ${analyzed.length} images.`);
      setProgressPct(100);
    } catch (err: any) {
      setError(err?.message || "Batch test-set check failed");
    } finally {
      setRunning(false);
    }
  };

  // Summary statistics
  const getTrueLabel = (ins: Inspection): "normal" | "defective" | null => {
    if (ins.ground_truth_label === "normal" || ins.ground_truth_label === "defective") {
      return ins.ground_truth_label;
    }
    const fn = ins.original_filename || "";
    const base = fn.split("/").pop() || fn;
    return labelsMap[base]?.label || null;
  };

  const getDecisionRaw = (ins: Inspection): "PASS" | "FAIL" | "REVIEW" => {
    const raw = ins.ml_analysis?.decision_raw;
    if (raw === "PASS" || raw === "FAIL" || raw === "REVIEW") return raw;
    if (ins.decision === "pass") return "PASS";
    if (ins.decision === "fail") return "FAIL";
    return "REVIEW";
  };

  let truePass = 0;
  let falsePass = 0;
  let trueFail = 0;
  let falseFail = 0;
  let reviewCount = 0;
  let labeledCount = 0;

  results.forEach((ins) => {
    const dec = getDecisionRaw(ins);
    if (dec === "REVIEW") {
      reviewCount++;
      return;
    }
    const tl = getTrueLabel(ins);
    if (!tl) return;
    labeledCount++;
    if (tl === "normal" && dec === "PASS") truePass++;
    else if (tl === "defective" && dec === "PASS") falsePass++;
    else if (tl === "defective" && dec === "FAIL") trueFail++;
    else if (tl === "normal" && dec === "FAIL") falseFail++;
  });

  const precision = trueFail + falseFail > 0 ? trueFail / (trueFail + falseFail) : 0;
  const recall = trueFail + falsePass > 0 ? trueFail / (trueFail + falsePass) : 0;
  const accuracy = labeledCount > 0 ? (truePass + trueFail) / labeledCount : 0;

  const exportCsv = () => {
    const header = "inspection_id,filename,true_label,decision,patchcore_score,unet_max_prob,mask_area_px,correct\n";
    const rows = results.map((ins) => {
      const fn = ins.original_filename || `insp_${ins.id}`;
      const tl = getTrueLabel(ins) || "";
      const dec = getDecisionRaw(ins);
      const pc = ins.ml_analysis?.patchcore_score ?? "";
      const up = ins.ml_analysis?.unet_max_prob ?? "";
      const area = ins.ml_analysis?.mask_area_px ?? 0;
      let corr = "";
      if (dec === "REVIEW") corr = "REVIEW";
      else if (tl === "normal") corr = dec === "PASS" ? "TRUE" : "FALSE";
      else if (tl === "defective") corr = dec === "FAIL" ? "TRUE" : "FALSE";
      return `${ins.id},"${fn}",${tl},${dec},${pc},${up},${area},${corr}`;
    });
    const blob = new Blob([header + rows.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "bottle_test_check_results.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <ProtectedRoute allowedRoles={["quality_engineer", "supervisor", "admin"]}>
      <div className="space-y-6">
        {/* Scope Banner */}
        <div className="flex items-center gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 px-4 py-2.5 text-xs text-amber-200">
          <AlertCircle className="h-4 w-4 shrink-0 text-amber-400" />
          <span>
            <strong>Model Scope Notice:</strong> Trained and validated on MVTec AD bottle images only. Results on other products or camera setups are not reliable.
          </span>
        </div>

        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between border-b border-slate-800 pb-4 gap-3">
          <div>
            <h1 className="text-2xl font-bold text-white flex items-center gap-2">
              <FlaskConical className="h-6 w-6 text-emerald-400" />
              Test-Set Check (Batch Evaluation)
            </h1>
            <p className="text-xs text-slate-400 mt-1">
              Upload multiple images (and an optional ground-truth CSV) to run frozen PatchCore + U-Net v2 analysis across the batch.
            </p>
          </div>
          {results.length > 0 && (
            <button
              onClick={exportCsv}
              className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3.5 py-2 text-xs font-medium text-white hover:bg-slate-700 transition"
            >
              <Download className="h-3.5 w-3.5 text-sky-400" />
              Export CSV
            </button>
          )}
        </div>

        {error && (
          <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-300">
            {error}
          </div>
        )}

        {/* Controls */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 rounded-xl border border-slate-800 bg-slate-900/60 p-4">
          <div>
            <label className="block text-xs font-medium text-slate-400 mb-1">Product</label>
            <select
              value={selectedProductId}
              onChange={(e) => setSelectedProductId(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-xs text-white"
            >
              {products.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name} ({p.sku})
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-400 mb-1">
              Images ({files.length} selected)
            </label>
            <input
              type="file"
              multiple
              accept=".png,.jpg,.jpeg,.bmp,.tiff,.webp"
              onChange={(e) => setFiles(Array.from(e.target.files || []))}
              className="w-full text-xs text-slate-300 file:mr-3 file:rounded-lg file:border-0 file:bg-sky-500/20 file:px-3 file:py-1.5 file:text-xs file:font-semibold file:text-sky-300 hover:file:bg-sky-500/30"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-400 mb-1">
              Optional Labels CSV {csvName ? `(${csvName})` : "(filename,label)"}
            </label>
            <input
              type="file"
              accept=".csv"
              onChange={handleCsvUpload}
              className="w-full text-xs text-slate-300 file:mr-3 file:rounded-lg file:border-0 file:bg-slate-800 file:px-3 file:py-1.5 file:text-xs file:font-semibold file:text-slate-200 hover:file:bg-slate-700"
            />
          </div>
        </div>

        <div className="flex items-center gap-4">
          <button
            onClick={handleRunTestCheck}
            disabled={running || files.length === 0}
            className="flex items-center gap-2 rounded-lg bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-50 transition"
          >
            <Play className="h-3.5 w-3.5" />
            {running ? "Running Batch Analysis..." : `Upload & Analyze ${files.length} Images`}
          </button>
          {progressText && (
            <div className="flex-1 space-y-1">
              <div className="flex justify-between text-[11px] text-slate-400">
                <span>{progressText}</span>
                <span>{progressPct}%</span>
              </div>
              <div className="h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
                <div className="h-full bg-emerald-500 transition-all" style={{ width: `${progressPct}%` }} />
              </div>
            </div>
          )}
        </div>

        {/* Summary Cards */}
        {results.length > 0 && (
          <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-3">
            {[
              { label: "True Pass", val: truePass, color: "text-emerald-400" },
              { label: "False Pass (FN)", val: falsePass, color: "text-rose-400" },
              { label: "True Fail", val: trueFail, color: "text-emerald-400" },
              { label: "False Fail (FP)", val: falseFail, color: "text-rose-400" },
              { label: "REVIEW Cases", val: reviewCount, color: "text-amber-400" },
              { label: "Precision", val: labeledCount > 0 ? `${(precision * 100).toFixed(1)}%` : "—", color: "text-sky-400" },
              { label: "Recall", val: labeledCount > 0 ? `${(recall * 100).toFixed(1)}%` : "—", color: "text-sky-400" },
              { label: "Accuracy", val: labeledCount > 0 ? `${(accuracy * 100).toFixed(1)}%` : "—", color: "text-white" },
            ].map((c) => (
              <div key={c.label} className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-[11px] text-slate-400">{c.label}</div>
                <div className={`text-lg font-bold font-mono mt-1 ${c.color}`}>{c.val}</div>
              </div>
            ))}
          </div>
        )}

        {/* Results Table */}
        {results.length > 0 && (
          <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/60">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 bg-slate-950/60 text-slate-400 uppercase text-[10px]">
                <tr>
                  <th className="px-4 py-3">Filename</th>
                  <th className="px-4 py-3">True Label</th>
                  <th className="px-4 py-3">Decision</th>
                  <th className="px-4 py-3">PatchCore Score</th>
                  <th className="px-4 py-3">U-Net Max Prob</th>
                  <th className="px-4 py-3">Mask Area</th>
                  <th className="px-4 py-3">Correct</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800 text-slate-200">
                {results.map((ins) => {
                  const fn = ins.original_filename || `insp_${ins.id}`;
                  const tl = getTrueLabel(ins);
                  const dec = getDecisionRaw(ins);
                  let corr = "—";
                  let corrCls = "text-slate-500";
                  if (dec === "REVIEW") {
                    corr = "REVIEW";
                    corrCls = "text-amber-400 font-semibold";
                  } else if (tl === "normal") {
                    const ok = dec === "PASS";
                    corr = ok ? "Correct" : "False Alarm";
                    corrCls = ok ? "text-emerald-400" : "text-rose-400 font-semibold";
                  } else if (tl === "defective") {
                    const ok = dec === "FAIL";
                    corr = ok ? "Correct" : "Missed";
                    corrCls = ok ? "text-emerald-400" : "text-rose-400 font-semibold";
                  }
                  return (
                    <tr key={ins.id} className="hover:bg-slate-800/40">
                      <td className="px-4 py-2.5 font-mono">
                        <Link href={`/inspections/${ins.id}`} className="text-sky-400 hover:underline">
                          {fn}
                        </Link>
                      </td>
                      <td className="px-4 py-2.5">{tl || "—"}</td>
                      <td className="px-4 py-2.5">
                        <span
                          className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${
                            dec === "PASS"
                              ? "bg-emerald-500/20 text-emerald-300"
                              : dec === "FAIL"
                              ? "bg-rose-500/20 text-rose-300"
                              : "bg-amber-500/20 text-amber-300"
                          }`}
                        >
                          {dec}
                        </span>
                      </td>
                      <td className="px-4 py-2.5 font-mono">{ins.ml_analysis?.patchcore_score?.toFixed(2) ?? "—"}</td>
                      <td className="px-4 py-2.5 font-mono">{ins.ml_analysis?.unet_max_prob?.toFixed(4) ?? "—"}</td>
                      <td className="px-4 py-2.5 font-mono">{ins.ml_analysis?.mask_area_px ?? 0} px</td>
                      <td className={`px-4 py-2.5 ${corrCls}`}>{corr}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </ProtectedRoute>
  );
}
