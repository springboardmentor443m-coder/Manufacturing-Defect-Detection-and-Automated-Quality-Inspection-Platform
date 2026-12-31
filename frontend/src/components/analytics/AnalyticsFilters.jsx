import React, { useMemo } from 'react';
import {
  AlertTriangle,
  CalendarDays,
  Clock3,
  Filter,
  RefreshCw,
  RotateCcw,
  SlidersHorizontal,
} from 'lucide-react';
import { Panel } from './AnalyticsUi';
import {
  formatDate,
  formatDateTime,
  formatNumber,
  localDateRange,
  pretty,
} from './analyticsUtils';

const PRESETS = [
  { id: 'all', label: 'All time', days: null },
  { id: '7d', label: '7 days', days: 7 },
  { id: '30d', label: '30 days', days: 30 },
  { id: '90d', label: '90 days', days: 90 },
];

const fieldClass =
  'h-9 rounded-lg border bg-white px-2.5 text-[11.5px] font-medium text-ink outline-none transition focus:border-cobalt focus:ring-2 focus:ring-cobalt/15';

export default function AnalyticsFilters({
  filters,
  onChange,
  onReset,
  onRefresh,
  refreshing,
  rangeError,
  meta,
  totalInspections,
  initialLoading,
}) {
  const available = meta?.available_categories || [];
  const hasActiveFilters = Boolean(filters.startDate || filters.endDate || filters.categories.length);

  const activePreset = useMemo(() => {
    if (!filters.startDate && !filters.endDate) return 'all';
    for (const preset of PRESETS) {
      if (!preset.days) continue;
      const range = localDateRange(preset.days);
      if (filters.startDate === range.startDate && filters.endDate === range.endDate) return preset.id;
    }
    return null;
  }, [filters.startDate, filters.endDate]);

  function applyPreset(preset) {
    if (!preset.days) {
      onChange({ ...filters, startDate: '', endDate: '' });
      return;
    }
    const range = localDateRange(preset.days);
    onChange({ ...filters, ...range });
  }

  function toggleCategory(category) {
    const selected = filters.categories.includes(category)
      ? filters.categories.filter((item) => item !== category)
      : [...filters.categories, category];
    onChange({ ...filters, categories: selected });
  }

  const historyRange = meta?.available_date_range;
  const historyText = historyRange?.min_date
    ? historyRange.min_date === historyRange.max_date
      ? formatDate(historyRange.min_date)
      : `${formatDate(historyRange.min_date)} – ${formatDate(historyRange.max_date)}`
    : 'No records yet';

  return (
    <Panel className="relative overflow-hidden">
      {refreshing ? (
        <div className="absolute inset-x-0 top-0 h-0.5 overflow-hidden bg-cobalt-soft" aria-hidden="true">
          <div className="h-full w-1/3 animate-pulse rounded-full bg-cobalt" />
        </div>
      ) : null}

      <div className="flex flex-col gap-4">
        <div className="flex flex-col gap-4 xl:flex-row xl:items-start xl:justify-between">
          <div className="min-w-0">
            <div className="flex items-start gap-2.5">
              <span className="grid h-8 w-8 shrink-0 place-items-center rounded-lg bg-ink text-white">
                <SlidersHorizontal size={15} />
              </span>
              <div>
                <h3 className="font-display text-[14px] font-semibold leading-tight tracking-[-0.02em] text-ink">
                  Analysis filters
                </h3>
                <p className="mt-1 max-w-[520px] text-[11px] leading-relaxed text-muted">
                  Filter every KPI, trend and defect breakdown by date range and product category. Changes apply automatically.
                </p>
              </div>
            </div>

            <div className="mt-4 flex flex-col gap-3">
              <div className="flex flex-wrap items-end gap-x-3 gap-y-2.5">
                <label className="flex flex-col gap-1.5">
                  <span className="font-mono text-[9px] font-semibold uppercase tracking-[0.12em] text-muted">
                    From date
                  </span>
                  <input
                    type="date"
                    aria-label="Start date"
                    aria-invalid={Boolean(rangeError)}
                    value={filters.startDate}
                    onChange={(event) => onChange({ ...filters, startDate: event.target.value })}
                    className={`${fieldClass} w-[142px] ${
                      rangeError ? 'border-danger focus:border-danger focus:ring-danger/15' : 'border-line'
                    }`}
                  />
                </label>
                <span className="hidden pb-2 text-[12px] text-muted sm:inline" aria-hidden="true">
                  →
                </span>
                <label className="flex flex-col gap-1.5">
                  <span className="font-mono text-[9px] font-semibold uppercase tracking-[0.12em] text-muted">
                    To date
                  </span>
                  <input
                    type="date"
                    aria-label="End date"
                    aria-invalid={Boolean(rangeError)}
                    value={filters.endDate}
                    onChange={(event) => onChange({ ...filters, endDate: event.target.value })}
                    className={`${fieldClass} w-[142px] ${
                      rangeError ? 'border-danger focus:border-danger focus:ring-danger/15' : 'border-line'
                    }`}
                  />
                </label>

                <div className="flex flex-col gap-1.5">
                  <span className="flex items-center gap-1.5 font-mono text-[9px] font-semibold uppercase tracking-[0.12em] text-muted">
                    <CalendarDays size={11} /> Quick range
                  </span>
                  <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Quick date ranges">
                    {PRESETS.map((preset) => {
                      const active = activePreset === preset.id;
                      return (
                        <button
                          key={preset.id}
                          type="button"
                          aria-pressed={active}
                          onClick={() => applyPreset(preset)}
                          className={`h-9 rounded-lg border px-2.5 text-[11px] font-semibold transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cobalt/30 ${
                            active
                              ? 'border-cobalt bg-cobalt-soft text-cobalt'
                              : 'border-line bg-white text-ink-2 hover:border-cobalt/40 hover:text-cobalt'
                          }`}
                        >
                          {preset.label}
                        </button>
                      );
                    })}
                  </div>
                </div>
              </div>

              {rangeError ? (
                <p className="flex items-center gap-1.5 text-[11px] font-medium text-danger" role="alert">
                  <AlertTriangle size={13} /> {rangeError}
                </p>
              ) : null}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {refreshing ? (
              <span className="inline-flex h-9 items-center gap-1.5 px-1 text-[10.5px] font-medium text-cobalt">
                <span className="h-3 w-3 animate-spin rounded-full border-2 border-cobalt/25 border-t-cobalt" />
                Updating
              </span>
            ) : null}
            <button
              type="button"
              onClick={onReset}
              disabled={!hasActiveFilters}
              className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-line bg-white px-3 text-[11.5px] font-semibold text-ink-2 transition hover:border-ink/30 hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cobalt/30 disabled:cursor-not-allowed disabled:opacity-45"
            >
              <RotateCcw size={13} /> Reset
            </button>
            <button
              type="button"
              onClick={onRefresh}
              disabled={refreshing || Boolean(rangeError)}
              className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-line bg-white px-3 text-[11.5px] font-semibold text-ink-2 transition hover:border-cobalt/40 hover:text-cobalt focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cobalt/30 disabled:cursor-not-allowed disabled:opacity-45"
            >
              <RefreshCw size={13} className={refreshing ? 'animate-spin' : ''} /> Refresh
            </button>
          </div>
        </div>

        <div className="h-px bg-line-soft" />

        <div className="flex flex-col gap-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Filter size={13} className="text-cobalt" />
              <span className="font-mono text-[9.5px] font-semibold uppercase tracking-[0.12em] text-muted">
                Product categories
              </span>
            </div>
            <span className="text-[10.5px] text-muted">
              {filters.categories.length
                ? `${filters.categories.length} selected · combinations supported`
                : 'All categories included'}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              aria-pressed={filters.categories.length === 0}
              onClick={() => onChange({ ...filters, categories: [] })}
              className={`inline-flex h-8 items-center rounded-full border px-3 text-[11.5px] font-semibold transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cobalt/30 ${
                filters.categories.length === 0
                  ? 'border-ink bg-ink text-white shadow-[0_6px_14px_-8px_rgba(18,22,36,0.65)]'
                  : 'border-line bg-white text-ink-2 hover:border-ink/30 hover:text-ink'
              }`}
            >
              All categories
            </button>

            {initialLoading && !available.length
              ? Array.from({ length: 5 }).map((_, index) => (
                  <span key={index} className="h-8 w-24 animate-pulse rounded-full bg-paper" />
                ))
              : available.map((item) => {
                  const active = filters.categories.includes(item.category);
                  return (
                    <button
                      key={item.category}
                      type="button"
                      aria-pressed={active}
                      title={`${formatNumber(item.count)} inspection${
                        Number(item.count) === 1 ? '' : 's'
                      } recorded in full history`}
                      onClick={() => toggleCategory(item.category)}
                      className={`inline-flex h-8 items-center gap-1.5 rounded-full border px-3 text-[11.5px] font-semibold transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cobalt/30 ${
                        active
                          ? 'border-cobalt bg-cobalt text-white shadow-[0_6px_14px_-8px_rgba(47,75,255,0.85)]'
                          : 'border-line bg-white text-ink-2 hover:border-cobalt/40 hover:text-cobalt'
                      }`}
                    >
                      <span
                        className="h-1.5 w-1.5 rounded-full"
                        style={{
                          backgroundColor: active ? 'rgba(255,255,255,0.9)' : '#c3c8d4',
                        }}
                        aria-hidden="true"
                      />
                      {pretty(item.category)}
                      <span
                        className={`rounded-full px-1.5 py-0.5 font-mono text-[9px] font-semibold ${
                          active ? 'bg-white/20 text-white' : 'bg-paper text-muted'
                        }`}
                      >
                        {formatNumber(item.count)}
                      </span>
                    </button>
                  );
                })}

            {!initialLoading && !available.length ? (
              <span className="text-[11px] text-muted">No categories recorded yet</span>
            ) : null}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5 border-t border-line-soft pt-3 text-[10.5px] text-muted">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-1.5 w-1.5 rounded-full bg-cobalt" aria-hidden="true" />
            <b className="font-semibold text-ink-2">{formatNumber(totalInspections)}</b> inspections in view
          </span>
          <span className="inline-flex items-center gap-1.5">
            <Clock3 size={12} /> History available: {historyText}
          </span>
          <span className="ml-auto">
            {meta?.generated_at ? `Refreshed ${formatDateTime(meta.generated_at)}` : 'Waiting for data'}
          </span>
        </div>
      </div>
    </Panel>
  );
}
