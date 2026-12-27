import React from "react";

const DECISION_STYLES = {
  PASS: "bg-[#ECFDF5] text-[#059669] border-[#A7F3D0]",
  REVIEW: "bg-[#FFFBEB] text-[#D97706] border-[#FDE68A]",
  REWORK: "bg-[#FFF7ED] text-[#C2410C] border-[#FED7AA]",
  REJECT: "bg-[#FEF2F2] text-[#DC2626] border-[#FECACA]",
};

export default function DecisionBadge({ decision }) {
  const key = (decision || "REVIEW").toUpperCase();
  const style = DECISION_STYLES[key] || DECISION_STYLES.REVIEW;
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-semibold tracking-wide ${style}`}
    >
      {key}
    </span>
  );
}
