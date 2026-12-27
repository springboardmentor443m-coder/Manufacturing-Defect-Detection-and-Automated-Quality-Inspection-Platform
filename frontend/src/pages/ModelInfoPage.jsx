import React, { useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, Cpu, XCircle } from "lucide-react";
import { fetchModelsInfo } from "../api/client";

export default function ModelInfoPage() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetchModelsInfo()
      .then(setData)
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div className="vi-card p-8 text-center text-sm text-[#64748B]">
        Loading model information...
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-[#0F172A]">Model Information</h1>
        <p className="text-sm text-[#64748B] mt-1">{data?.disclaimer}</p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {(data?.models || []).map((model) => (
          <div
            key={model.id}
            className="vi-card vi-card-hover p-6 space-y-5"
          >
            <div className="flex items-start justify-between gap-3">
              <div>
                <div className="flex items-center gap-2">
                  <div className="p-1.5 rounded-lg bg-[#E0F2FE] text-[#0284C7]">
                    <Cpu className="h-5 w-5" />
                  </div>
                  <h2 className="text-lg font-bold text-[#0F172A]">
                    {model.name}
                  </h2>
                </div>
                <p className="text-xs text-[#64748B] mt-1">
                  {model.paradigm} &bull; Version: {model.version}
                </p>
              </div>
              {model.artifact_available ? (
                <span className="inline-flex items-center gap-1 rounded-full bg-[#ECFDF5] border border-[#A7F3D0] px-2.5 py-1 text-xs font-semibold text-[#059669]">
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  Checkpoint Ready
                </span>
              ) : (
                <span className="inline-flex items-center gap-1 rounded-full bg-[#FEF2F2] border border-[#FECACA] px-2.5 py-1 text-xs font-semibold text-[#DC2626]">
                  <XCircle className="h-3.5 w-3.5" />
                  Checkpoint Missing
                </span>
              )}
            </div>

            <p className="text-sm text-[#1E293B]">{model.description}</p>

            <div className="text-xs text-[#64748B] bg-[#F8FAFC] rounded-lg p-3 border border-[#E2E8F0]">
              <div>
                <span className="font-semibold text-[#0F172A]">
                  Architecture:
                </span>{" "}
                {model.architecture}
              </div>
              <div className="mt-1 font-mono break-all">
                <span className="font-sans font-semibold text-[#0F172A]">
                  Expected Path:
                </span>{" "}
                {model.expected_artifact_path}
              </div>
            </div>

            {model.category_details && Object.keys(model.category_details).length > 0 && (
              <div>
                <h3 className="text-xs font-semibold uppercase tracking-wider text-[#64748B] mb-2">
                  Category Checkpoints & Validated Thresholds
                </h3>
                <div className="space-y-2">
                  {Object.entries(model.category_details).map(([catKey, detail]) => (
                    <div
                      key={catKey}
                      className="rounded-lg bg-[#F8FAFC] p-2.5 border border-[#E2E8F0] flex flex-wrap items-center justify-between gap-2 text-xs"
                    >
                      <div>
                        <span className="font-semibold text-[#0F172A]">
                          {detail.display_name}
                        </span>
                        <span className="text-[#64748B] ml-2">
                          {detail.validated_thresholds?.image_threshold !== undefined
                            ? `Image: ${detail.validated_thresholds.image_threshold.toFixed(4)} | `
                            : ""}
                          Pixel: {detail.validated_thresholds?.pixel_threshold?.toFixed(4)}
                        </span>
                      </div>
                      <span
                        className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 font-semibold ${
                          detail.artifact_available
                            ? "bg-[#ECFDF5] text-[#059669]"
                            : "bg-[#FEF2F2] text-[#DC2626]"
                        }`}
                      >
                        {detail.artifact_available ? "Ready" : "Missing"}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wider text-[#64748B] mb-2">
                Recorded Evaluation Metrics (Custom Test Split)
              </h3>
              <div className="grid grid-cols-3 gap-3 text-sm">
                <div className="rounded-lg bg-[#F0F9FF] p-2.5 border border-[#E0F2FE]">
                  <div className="text-xs text-[#64748B]">Image AUROC</div>
                  <div className="font-bold text-[#0F172A]">
                    {model.experimental_metrics.image_auroc.toFixed(4)}
                  </div>
                </div>
                <div className="rounded-lg bg-[#F0F9FF] p-2.5 border border-[#E0F2FE]">
                  <div className="text-xs text-[#64748B]">Pixel AUROC</div>
                  <div className="font-bold text-[#0F172A]">
                    {model.experimental_metrics.pixel_auroc.toFixed(4)}
                  </div>
                </div>
                <div className="rounded-lg bg-[#F0F9FF] p-2.5 border border-[#E0F2FE]">
                  <div className="text-xs text-[#64748B]">Mean Dice</div>
                  <div className="font-bold text-[#0F172A]">
                    {model.experimental_metrics.mean_dice.toFixed(4)}
                  </div>
                </div>
                <div className="rounded-lg bg-[#F8FAFC] p-2.5 border border-[#E2E8F0]">
                  <div className="text-xs text-[#64748B]">Image Recall</div>
                  <div className="font-bold text-[#0F172A]">
                    {model.experimental_metrics.image_recall.toFixed(4)}
                  </div>
                </div>
                <div className="rounded-lg bg-[#F8FAFC] p-2.5 border border-[#E2E8F0]">
                  <div className="text-xs text-[#64748B]">Image FPR</div>
                  <div className="font-bold text-[#0F172A]">
                    {model.experimental_metrics.image_fpr.toFixed(4)}
                  </div>
                </div>
                <div className="rounded-lg bg-[#F8FAFC] p-2.5 border border-[#E2E8F0]">
                  <div className="text-xs text-[#64748B]">Normal Pixel FPR</div>
                  <div className="font-bold text-[#0F172A]">
                    {model.experimental_metrics.normal_pixel_fpr.toFixed(4)}
                  </div>
                </div>
              </div>
            </div>

            <div className="rounded-lg bg-[#FFFBEB] border border-[#FDE68A] p-3 text-xs text-[#92400E] space-y-1">
              <div className="font-semibold flex items-center gap-1.5">
                <AlertTriangle className="h-3.5 w-3.5 text-[#D97706]" />
                Known Limitations
              </div>
              <ul className="list-disc pl-4 space-y-1">
                {model.limitations.map((lim, i) => (
                  <li key={i}>{lim}</li>
                ))}
              </ul>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
