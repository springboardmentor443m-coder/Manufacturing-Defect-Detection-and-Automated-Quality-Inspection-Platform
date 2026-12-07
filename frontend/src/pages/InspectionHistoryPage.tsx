import { useEffect, useState, type FormEvent } from "react";
import { Link, useNavigate } from "react-router-dom";
import { Search } from "lucide-react";
import { ErrorBanner } from "../components/common/StateFeedback";
import { DispositionBadge, LifecycleBadge } from "../components/common/StatusBadge";
import { AppShell } from "../components/layout/AppShell";
import { ApiError } from "../services/apiClient";
import { inspectionService } from "../services/inspectionService";
import {
  getSessionInspections,
  recordSessionInspection,
  subscribeSessionInspections,
} from "../services/sessionHistory";
import type { SessionInspectionEntry } from "../types/api";
import {
  formatCategoryLabel,
  formatModelModeLabel,
  formatTimestamp,
} from "../utils/formatters";
import { isValidUuid } from "../utils/validation";

export function InspectionHistoryPage() {
  const navigate = useNavigate();
  const [lookupId, setLookupId] = useState("");
  const [lookupError, setLookupError] = useState<ApiError | Error | string | null>(
    null
  );
  const [lookingUp, setLookingUp] = useState(false);
  const [sessionEntries, setSessionEntries] = useState<SessionInspectionEntry[]>(() =>
    getSessionInspections()
  );

  useEffect(() => {
    return subscribeSessionInspections(() => {
      setSessionEntries(getSessionInspections());
    });
  }, []);

  async function handleLookup(e: FormEvent) {
    e.preventDefault();
    setLookupError(null);
    const trimmed = lookupId.trim();
    if (!trimmed) {
      setLookupError("Enter an inspection UUID to retrieve its persisted record.");
      return;
    }
    if (!isValidUuid(trimmed)) {
      setLookupError(
        "Inspection ID must be a valid UUID (e.g., 550e8400-e29b-41d4-a716-446655440000)."
      );
      return;
    }

    setLookingUp(true);
    try {
      const result = await inspectionService.getInspection(trimmed);
      recordSessionInspection(result);
      navigate(`/inspections/${result.inspection_id}`, {
        state: { initialInspection: result },
      });
    } catch (err: unknown) {
      setLookupError(
        err instanceof Error ? err : new Error("Inspection lookup failed.")
      );
    } finally {
      setLookingUp(false);
    }
  }

  return (
    <AppShell
      pageTitle="Inspection History & Record Lookup"
      pageSubtitle="Retrieve persisted inspections by UUID via GET /inspections/{inspection_id}."
    >
      <div className="alert alert--info" role="note">
        <div>
          <strong>Backend Capability Disclosure — Paginated History API Not Implemented:</strong>{" "}
          The current FastAPI backend exposes <span className="mono">GET /inspections/{"{inspection_id}"}</span>{" "}
          for individual inspection retrieval and <span className="mono">GET /analytics/overview</span>{" "}
          for aggregated counts, but does not yet expose a paginated inspection list endpoint (e.g.{" "}
          <span className="mono">GET /inspections?page=1&amp;limit=20&amp;category=...</span>).
          To preserve accuracy, this frontend does not fabricate database history or store inspection images in browser{" "}
          <span className="mono">localStorage</span>.
        </div>
      </div>

      <section className="card" aria-labelledby="uuid-lookup-heading">
        <div className="card-header">
          <div>
            <h3 id="uuid-lookup-heading" className="card-title">
              Direct Backend Inspection Lookup (UUID)
            </h3>
            <p className="card-subtitle">
              Queries <span className="mono">GET /inspections/{"{inspection_id}"}</span> directly from PostgreSQL persistence.
            </p>
          </div>
        </div>

        <form
          onSubmit={handleLookup}
          style={{ display: "flex", gap: 10, flexWrap: "wrap", alignItems: "flex-end" }}
          noValidate
        >
          <div className="form-field" style={{ flex: 1, minWidth: 260 }}>
            <label htmlFor="lookup-inspection-id" className="form-label">
              Inspection UUID
            </label>
            <input
              id="lookup-inspection-id"
              type="text"
              className="form-input mono"
              placeholder="e.g. 550e8400-e29b-41d4-a716-446655440000"
              value={lookupId}
              onChange={(e) => {
                setLookupId(e.target.value);
                setLookupError(null);
              }}
              disabled={lookingUp}
            />
          </div>
          <button type="submit" className="btn btn-primary" disabled={lookingUp}>
            <Search size={14} aria-hidden="true" />
            {lookingUp ? "Retrieving..." : "Fetch Inspection"}
          </button>
        </form>

        {lookupError && (
          <div style={{ marginTop: 12 }}>
            <ErrorBanner title="Inspection Lookup Failed" error={lookupError} />
          </div>
        )}
      </section>

      <section className="card" aria-labelledby="session-history-heading">
        <div className="card-header">
          <div>
            <h3 id="session-history-heading" className="card-title">
              Current Browser Session Inspections (In-Memory Only)
            </h3>
            <p className="card-subtitle">
              Quick links to inspections submitted or retrieved during this active browser tab
              session. Cleared automatically on page reload; not a full database history list.
            </p>
          </div>
        </div>

        {sessionEntries.length === 0 ? (
          <p className="form-help" style={{ margin: 0 }}>
            No inspections have been submitted or looked up in this browser session yet.{" "}
            <Link to="/inspections/new">Submit an inspection</Link> or enter an inspection UUID above.
          </p>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Inspection ID</th>
                  <th>Category</th>
                  <th>Mode</th>
                  <th>Lifecycle</th>
                  <th>QC Disposition</th>
                  <th>Filename</th>
                  <th>Timestamp</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {sessionEntries.map((item) => (
                  <tr key={item.inspectionId}>
                    <td className="mono">{item.inspectionId}</td>
                    <td>{formatCategoryLabel(item.category)}</td>
                    <td>{formatModelModeLabel(item.modelMode)}</td>
                    <td>
                      <LifecycleBadge status={item.lifecycleStatus} />
                    </td>
                    <td>
                      {item.disposition ? (
                        <DispositionBadge disposition={item.disposition} />
                      ) : (
                        "—"
                      )}
                    </td>
                    <td>{item.originalFilename ?? "—"}</td>
                    <td>{formatTimestamp(item.createdAt)}</td>
                    <td>
                      <Link
                        to={`/inspections/${item.inspectionId}`}
                        className="btn btn-sm"
                      >
                        Open Results
                      </Link>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </AppShell>
  );
}
