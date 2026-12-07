import type { ReactNode } from "react";
import { AlertCircle, RefreshCw } from "lucide-react";
import { ApiError } from "../../services/apiClient";

export function LoadingPanel({ label = "Loading data..." }: { label?: string }) {
  return (
    <div className="card" role="status" aria-live="polite" aria-label={label}>
      <div className="skeleton" style={{ width: "36%", marginBottom: 12 }} />
      <div className="skeleton" style={{ width: "88%", marginBottom: 8 }} />
      <div className="skeleton" style={{ width: "72%", marginBottom: 8 }} />
      <div className="skeleton" style={{ width: "60%" }} />
      <p className="form-help" style={{ marginTop: 12, marginBottom: 0 }}>
        {label}
      </p>
    </div>
  );
}

export function ErrorBanner({
  title = "Request Failed",
  error,
  onRetry,
}: {
  title?: string;
  error: ApiError | Error | string;
  onRetry?: () => void;
}) {
  const message = typeof error === "string" ? error : error.message;
  const apiErr = error instanceof ApiError ? error : null;

  return (
    <div className="alert alert--error" role="alert">
      <div style={{ display: "flex", gap: 10, alignItems: "flex-start" }}>
        <AlertCircle size={18} style={{ flexShrink: 0, marginTop: 2 }} aria-hidden="true" />
        <div>
          <strong>{title}</strong>
          <div style={{ marginTop: 4 }}>{message}</div>
          {apiErr && (
            <div className="mono" style={{ marginTop: 6, opacity: 0.9 }}>
              Code: {apiErr.errorCode}
              {apiErr.status > 0 ? ` | HTTP ${apiErr.status}` : ""}
              {apiErr.requestId ? ` | Request ID: ${apiErr.requestId}` : ""}
            </div>
          )}
        </div>
      </div>
      {onRetry && (
        <button type="button" className="btn btn-sm" onClick={onRetry}>
          <RefreshCw size={14} aria-hidden="true" />
          Retry
        </button>
      )}
    </div>
  );
}

export function EmptyStateCard({
  title,
  description,
  action,
}: {
  title: string;
  description: string;
  action?: ReactNode;
}) {
  return (
    <div className="card empty-state">
      <h3>{title}</h3>
      <p>{description}</p>
      {action}
    </div>
  );
}
