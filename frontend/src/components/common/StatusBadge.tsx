import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  Clock,
  HelpCircle,
  Wrench,
  XCircle,
} from "lucide-react";
import { DISPOSITION_META } from "../../utils/formatters";
import type { QCDisposition } from "../../types/api";

export type StatusTone = "pass" | "review" | "rework" | "reject" | "undecided" | "info";

interface StatusBadgeProps {
  label: string;
  tone: StatusTone;
  ariaLabel?: string;
}

function ToneIcon({ tone }: { tone: StatusTone }) {
  const size = 14;
  switch (tone) {
    case "pass":
      return <CheckCircle2 size={size} aria-hidden="true" />;
    case "review":
      return <AlertTriangle size={size} aria-hidden="true" />;
    case "rework":
      return <Wrench size={size} aria-hidden="true" />;
    case "reject":
      return <XCircle size={size} aria-hidden="true" />;
    case "info":
      return <Clock size={size} aria-hidden="true" />;
    case "undecided":
    default:
      return <HelpCircle size={size} aria-hidden="true" />;
  }
}

export function StatusBadge({ label, tone, ariaLabel }: StatusBadgeProps) {
  return (
    <span
      className={`status-badge status-badge--${tone}`}
      role="status"
      aria-label={ariaLabel ?? label}
    >
      <ToneIcon tone={tone} />
      <span>{label}</span>
    </span>
  );
}

export function DispositionBadge({ disposition }: { disposition: QCDisposition }) {
  const meta = DISPOSITION_META[disposition] ?? DISPOSITION_META.UNDECIDED;
  return (
    <StatusBadge
      label={meta.label}
      tone={meta.tone}
      ariaLabel={`QC Disposition: ${meta.label}`}
    />
  );
}

export function LifecycleBadge({ status }: { status: string }) {
  const norm = status.toUpperCase();
  let tone: StatusTone = "undecided";
  if (norm === "COMPLETED") tone = "pass";
  else if (norm === "PARTIAL_FAILURE") tone = "review";
  else if (norm === "FAILED") tone = "reject";
  else if (norm === "PROCESSING" || norm === "PENDING") tone = "info";

  return (
    <span className={`status-badge status-badge--${tone}`} aria-label={`Lifecycle: ${norm}`}>
      {norm === "FAILED" ? (
        <AlertCircle size={14} aria-hidden="true" />
      ) : (
        <ToneIcon tone={tone} />
      )}
      <span>{norm}</span>
    </span>
  );
}
