import React from "react";

export default function Logo({ compact = false, lightText = false }) {
  return (
    <div className="flex items-center gap-3 select-none">
      <div className="relative flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-[#0284C7] to-[#0D9488] shadow-md shadow-[#0284C7]/20">
        <svg
          viewBox="0 0 32 32"
          className="h-6 w-6 text-white"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
        >
          <path d="M4 11V6a2 2 0 0 1 2-2h5" />
          <path d="M21 4h5a2 2 0 0 1 2 2v5" />
          <path d="M28 21v5a2 2 0 0 1-2 2h-5" />
          <path d="M11 28H6a2 2 0 0 1-2-2v-5" />
          <circle cx="16" cy="16" r="5" />
          <circle cx="16" cy="16" r="1.5" fill="currentColor" />
        </svg>
      </div>
      {!compact && (
        <div className="leading-tight">
          <div
            className={`text-base font-bold tracking-tight ${
              lightText ? "text-white" : "text-[#0F172A]"
            }`}
          >
            VisionInspect{" "}
            <span className={lightText ? "text-[#38BDF8]" : "text-[#0284C7]"}>
              AI
            </span>
          </div>
          <div
            className={`text-[11px] font-medium ${
              lightText ? "text-slate-300" : "text-[#64748B]"
            }`}
          >
            Quality Inspection Platform
          </div>
        </div>
      )}
    </div>
  );
}
