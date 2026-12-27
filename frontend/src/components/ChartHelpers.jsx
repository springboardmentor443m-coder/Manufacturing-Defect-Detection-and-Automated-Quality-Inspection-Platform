import React from "react";

export const CHART_COLORS = {
  blue: "#0284C7",
  teal: "#0D9488",
  green: "#059669",
  orange: "#D97706",
  red: "#DC2626",
  purple: "#8B5CF6",
};

export const SERIES_PALETTE = [
  CHART_COLORS.blue,
  CHART_COLORS.teal,
  CHART_COLORS.purple,
  CHART_COLORS.green,
  CHART_COLORS.orange,
  CHART_COLORS.red,
];

export const DECISION_CHART_COLORS = {
  PASS: CHART_COLORS.green,
  REVIEW: CHART_COLORS.orange,
  REWORK: CHART_COLORS.purple,
  REJECT: CHART_COLORS.red,
};

export function CustomChartTooltip({ active, payload, label, valueSuffix = "" }) {
  if (!active || !payload || payload.length === 0) {
    return null;
  }

  return (
    <div className="rounded-xl bg-[#FFFFFF] border border-[#E2E8F0] px-3.5 py-2.5 shadow-lg text-xs">
      {label !== undefined && label !== null && label !== "" && (
        <div className="font-semibold text-[#0F172A] mb-1.5 pb-1 border-b border-[#F1F5F9]">
          {label}
        </div>
      )}
      <div className="space-y-1">
        {payload.map((entry, idx) => (
          <div
            key={`${entry.name}-${idx}`}
            className="flex items-center justify-between gap-4"
          >
            <div className="flex items-center gap-2 text-[#64748B]">
              <span
                className="h-2.5 w-2.5 rounded-full shrink-0"
                style={{ backgroundColor: entry.color || entry.payload?.fill || CHART_COLORS.blue }}
              />
              <span>{entry.name}</span>
            </div>
            <span className="font-semibold text-[#0F172A] tabular-nums">
              {typeof entry.value === "number"
                ? entry.value.toLocaleString()
                : entry.value}
              {valueSuffix}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

export function InteractiveLegend({ items, hiddenKeys, onToggle }) {
  return (
    <div className="flex flex-wrap items-center justify-center gap-2 pt-2">
      {items.map((item) => {
        const isHidden = hiddenKeys.includes(item.key);
        return (
          <button
            key={item.key}
            type="button"
            onClick={() => onToggle(item.key)}
            className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium border transition-all ${
              isHidden
                ? "bg-[#F8FAFC] text-[#94A3B8] border-[#E2E8F0] line-through opacity-70"
                : "bg-[#FFFFFF] text-[#1E293B] border-[#E2E8F0] hover:bg-[#F1F5F9]"
            }`}
            title={isHidden ? `Show ${item.label}` : `Hide ${item.label}`}
          >
            <span
              className="h-2.5 w-2.5 rounded-full shrink-0"
              style={{
                backgroundColor: isHidden ? "#CBD5E1" : item.color,
              }}
            />
            <span>{item.label}</span>
          </button>
        );
      })}
    </div>
  );
}
