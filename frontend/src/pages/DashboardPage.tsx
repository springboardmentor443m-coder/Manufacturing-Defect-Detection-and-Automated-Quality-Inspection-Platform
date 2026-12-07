import { useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import { Filter, PlusSquare } from "lucide-react";
import { CountBreakdownCard } from "../components/analytics/CountBreakdownCard";
import {
  EmptyStateCard,
  ErrorBanner,
  LoadingPanel,
} from "../components/common/StateFeedback";
import { ModelAvailabilityPanel } from "../components/inspection/ModelAvailabilityPanel";
import { AppShell } from "../components/layout/AppShell";
import { useAsyncResource } from "../hooks/useAsyncResource";
import { useBackendStatus } from "../hooks/useBackendStatus";
import { analyticsService } from "../services/analyticsService";
import { ApiError } from "../services/apiClient";
import {
  formatCategoryLabel,
  formatModelModeLabel,
} from "../utils/formatters";

export function DashboardPage() {
  const { catalog, error: modelsError, refresh: refreshModels } = useBackendStatus();

  const [categoryInput, setCategoryInput] = useState<string>("");
  const [startDateInput, setStartDateInput] = useState<string>("");
  const [endDateInput, setEndDateInput] = useState<string>("");
  const [filterError, setFilterError] = useState<string | null>(null);

  const [appliedFilters, setAppliedFilters] = useState<{
    category?: string;
    startDate?: string;
    endDate?: string;
  }>({});

  const { data, loading, error, reload } = useAsyncResource(
    (signal) => analyticsService.getOverview(appliedFilters, signal),
    [appliedFilters.category, appliedFilters.startDate, appliedFilters.endDate]
  );

  const availableCategories =
    catalog?.categories.map((c) => c.category) ?? ["bottle", "metal_nut", "tile"];

  function handleApplyFilters(e: FormEvent) {
    e.preventDefault();
    if (startDateInput && endDateInput && startDateInput > endDateInput) {
      setFilterError("Start date/time must be earlier than or equal to End date/time.");
      return;
    }
    setFilterError(null);
    setAppliedFilters({
      category: categoryInput || undefined,
      startDate: startDateInput ? new Date(startDateInput).toISOString() : undefined,
      endDate: endDateInput ? new Date(endDateInput).toISOString() : undefined,
    });
  }

  function handleResetFilters() {
    setCategoryInput("");
    setStartDateInput("");
    setEndDateInput("");
    setFilterError(null);
    setAppliedFilters({});
  }

  const isDatabaseUnavailable =
    error instanceof ApiError && error.errorCode === "ERR_DATABASE_UNAVAILABLE";

  return (
    <AppShell
      pageTitle="Quality Inspection Dashboard"
      pageSubtitle="Live SQL-aggregated overview from GET /analytics/overview and model verification from GET /models."
    >
      <section className="card" aria-labelledby="analytics-filters-heading">
        <div className="card-header">
          <div>
            <h3 id="analytics-filters-heading" className="card-title">
              Analytics Filters
            </h3>
            <p className="card-subtitle">
              Filters map directly to backend query parameters on <span className="mono">/analytics/overview</span>.
            </p>
          </div>
          <Link to="/inspections/new" className="btn btn-primary btn-sm">
            <PlusSquare size={14} aria-hidden="true" />
            New Inspection
          </Link>
        </div>

        <form className="form-grid" onSubmit={handleApplyFilters} noValidate>
          <div className="form-field">
            <label htmlFor="dash-category" className="form-label">
              Product Category
            </label>
            <select
              id="dash-category"
              className="form-select"
              value={categoryInput}
              onChange={(e) => setCategoryInput(e.target.value)}
            >
              <option value="">All Categories</option>
              {availableCategories.map((cat) => (
                <option key={cat} value={cat}>
                  {formatCategoryLabel(cat)}
                </option>
              ))}
            </select>
          </div>

          <div className="form-field">
            <label htmlFor="dash-start" className="form-label">
              Start Date/Time (Local)
            </label>
            <input
              id="dash-start"
              type="datetime-local"
              className="form-input"
              value={startDateInput}
              onChange={(e) => setStartDateInput(e.target.value)}
            />
          </div>

          <div className="form-field">
            <label htmlFor="dash-end" className="form-label">
              End Date/Time (Local)
            </label>
            <input
              id="dash-end"
              type="datetime-local"
              className="form-input"
              value={endDateInput}
              onChange={(e) => setEndDateInput(e.target.value)}
            />
          </div>

          <div
            className="form-field"
            style={{ justifyContent: "flex-end", flexDirection: "row", alignItems: "flex-end", gap: 8 }}
          >
            <button type="submit" className="btn btn-primary">
              <Filter size={14} aria-hidden="true" />
              Apply Filters
            </button>
            <button type="button" className="btn" onClick={handleResetFilters}>
              Reset
            </button>
          </div>
        </form>

        {filterError && (
          <div style={{ marginTop: 12 }}>
            <ErrorBanner title="Invalid Filter Range" error={filterError} />
          </div>
        )}
      </section>

      {loading && <LoadingPanel label="Loading inspection analytics from backend..." />}

      {!loading && error && (
        <ErrorBanner
          title={
            isDatabaseUnavailable
              ? "Analytics Database Unavailable"
              : "Failed to Load Analytics Overview"
          }
          error={error}
          onRetry={reload}
        />
      )}

      {!loading && !error && data && (
        <>
          <section className="grid-kpis" aria-label="Inspection summary metrics">
            <div className="kpi-card">
              <div className="kpi-label">Total Inspections</div>
              <div className="kpi-value">{data.total_inspections}</div>
              <div className="kpi-note">Persisted records matching filters</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Completed</div>
              <div className="kpi-value">{data.completed_inspections}</div>
              <div className="kpi-note">Full pipeline completion</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Partial Failures</div>
              <div className="kpi-value">{data.partial_failure_inspections}</div>
              <div className="kpi-note">Dual run with single-model fault</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Failed</div>
              <div className="kpi-value">{data.failed_inspections}</div>
              <div className="kpi-note">Timed out, cancelled, or errored</div>
            </div>
          </section>

          {data.total_inspections === 0 ? (
            <EmptyStateCard
              title="No Inspections Recorded Yet"
              description="No inspection records matched your current filters in the database. Run an inspection to generate live QC dispositions and localization artifacts."
              action={
                <Link to="/inspections/new" className="btn btn-primary">
                  <PlusSquare size={15} aria-hidden="true" />
                  Submit First Inspection
                </Link>
              }
            />
          ) : (
            <div className="grid-2">
              <CountBreakdownCard
                title="Inspections by Product Category"
                subtitle="Authoritative counts from SQL GROUP BY"
                counts={data.counts_by_category}
                formatKey={formatCategoryLabel}
              />
              <CountBreakdownCard
                title="QC Disposition Distribution"
                subtitle="Separate from ML anomaly scores; unconfigured policies yield UNDECIDED"
                counts={data.counts_by_qc_disposition}
              />
              <CountBreakdownCard
                title="Lifecycle Status Distribution"
                subtitle="Execution pipeline outcome counts"
                counts={data.counts_by_lifecycle_status}
              />
              <CountBreakdownCard
                title="Inference Mode Distribution"
                subtitle="PatchCore vs U-Net vs Dual invocations"
                counts={data.counts_by_model_mode}
                formatKey={(k) => formatModelModeLabel(k)}
              />
            </div>
          )}
        </>
      )}

      {modelsError && (
        <ErrorBanner
          title="Model Availability Check Failed"
          error={modelsError}
          onRetry={refreshModels}
        />
      )}

      {catalog && <ModelAvailabilityPanel catalog={catalog} />}
    </AppShell>
  );
}
