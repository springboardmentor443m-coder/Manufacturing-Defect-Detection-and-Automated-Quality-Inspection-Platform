import React, { useEffect, useState } from 'react';
import { AlertTriangle, RefreshCw, RotateCcw } from 'lucide-react';
import api from '../../lib/api';
import { EmptyState, Panel } from './AnalyticsUi';
import AnalyticsFilters from './AnalyticsFilters';
import KpiCards from './KpiCards';
import TrendsPanel from './TrendsPanel';
import { DefectByCategoryCard, DefectByTypeCard } from './DefectDistribution';
import CategoryPerformance from './CategoryPerformance';
import ModelStats from './ModelStats';
import RecentActivity from './RecentActivity';

const EMPTY_FILTERS = { startDate: '', endDate: '', categories: [] };

function AnalyticsSkeleton() {
  return (
    <div className="space-y-5" aria-hidden="true">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-3 min-[1400px]:grid-cols-5">
        {Array.from({ length: 5 }).map((_, index) => (
          <div
            key={index}
            className="animate-pulse rounded-2xl border border-line bg-white p-5"
          >
            <div className="flex items-center justify-between gap-3">
              <span className="h-2.5 w-24 rounded bg-paper" />
              <span className="h-9 w-9 rounded-xl bg-paper" />
            </div>
            <span className="mt-4 block h-8 w-20 rounded bg-paper" />
            <span className="mt-3 block h-2.5 w-36 rounded bg-paper" />
            <span className="mt-5 block h-1.5 w-full rounded-full bg-paper" />
          </div>
        ))}
      </div>
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-3">
        <div className="h-[410px] animate-pulse rounded-2xl border border-line bg-white xl:col-span-2" />
        <div className="h-[410px] animate-pulse rounded-2xl border border-line bg-white" />
      </div>
      <div className="h-[260px] animate-pulse rounded-2xl border border-line bg-white" />
      <div className="h-[300px] animate-pulse rounded-2xl border border-line bg-white" />
    </div>
  );
}

function errorMessage(error) {
  const detail = error?.response?.data?.detail;
  if (typeof detail === 'string') return detail;
  if (detail) return JSON.stringify(detail);
  return error?.message || 'Unable to load quality analytics data.';
}

export default function AdvancedQualityAnalytics({ onOpenHistory }) {
  const [filters, setFilters] = useState(EMPTY_FILTERS);
  const [dashboard, setDashboard] = useState(null);
  const [initialLoading, setInitialLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState('');
  const [reloadKey, setReloadKey] = useState(0);

  const categoryKey = filters.categories.join(',');
  const rangeError =
    filters.startDate && filters.endDate && filters.startDate > filters.endDate
      ? 'Start date must be on or before end date.'
      : '';

  useEffect(() => {
    if (rangeError) {
      setRefreshing(false);
      return undefined;
    }

    const controller = new AbortController();
    const firstLoad = !dashboard;
    if (firstLoad) setInitialLoading(true);
    else setRefreshing(true);
    setError('');

    const params = {};
    if (filters.startDate) params.start_date = filters.startDate;
    if (filters.endDate) params.end_date = filters.endDate;
    if (filters.categories.length) params.category = filters.categories.join(',');

    const timer = setTimeout(() => {
      api
        .get('/analytics/dashboard', { params, signal: controller.signal })
        .then((response) => {
          if (controller.signal.aborted) return;
          setDashboard(response.data);
        })
        .catch((err) => {
          if (controller.signal.aborted) return;
          setError(errorMessage(err));
        })
        .finally(() => {
          if (controller.signal.aborted) return;
          setInitialLoading(false);
          setRefreshing(false);
        });
    }, 150);

    return () => {
      clearTimeout(timer);
      controller.abort();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [filters.startDate, filters.endDate, categoryKey, reloadKey, rangeError]);

  function resetFilters() {
    setFilters(EMPTY_FILTERS);
    setReloadKey((key) => key + 1);
  }

  function refresh() {
    setReloadKey((key) => key + 1);
  }

  const totalInspections = dashboard?.kpis?.total_inspections ?? 0;

  return (
    <div className="vi-analytics min-w-0 space-y-5">
      <AnalyticsFilters
        filters={filters}
        onChange={setFilters}
        onReset={resetFilters}
        onRefresh={refresh}
        refreshing={refreshing}
        rangeError={rangeError}
        meta={dashboard?.meta}
        totalInspections={totalInspections}
        initialLoading={initialLoading}
      />

      {error ? (
        <div
          role="alert"
          className="flex flex-wrap items-start justify-between gap-3 rounded-xl border border-danger/20 bg-danger-soft px-4 py-3 text-[11.5px] leading-relaxed text-danger"
        >
          <span className="flex min-w-0 items-start gap-2">
            <AlertTriangle size={15} className="mt-0.5 shrink-0" />
            <span>
              <b className="font-semibold">Analytics request failed.</b> {error}
            </span>
          </span>
          <button
            type="button"
            onClick={() => setError('')}
            className="shrink-0 rounded-lg border border-danger/25 bg-white/70 px-2.5 py-1 text-[10.5px] font-semibold text-danger transition hover:bg-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-danger/25"
          >
            Dismiss
          </button>
        </div>
      ) : null}

      {initialLoading ? (
        <AnalyticsSkeleton />
      ) : !dashboard ? (
        <Panel>
          <EmptyState
            icon={AlertTriangle}
            title="Quality analytics are unavailable"
            hint={error || 'The backend did not return analytics data. Confirm the FastAPI server is running and signed in, then retry.'}
            action={
              <button
                type="button"
                onClick={refresh}
                className="mt-2 inline-flex h-9 items-center gap-1.5 rounded-lg bg-ink px-3.5 text-[11.5px] font-semibold text-white transition hover:bg-cobalt focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cobalt/30"
              >
                <RefreshCw size={13} /> Retry request
              </button>
            }
          />
        </Panel>
      ) : (
        <div
          className={`space-y-5 transition-opacity duration-200 ${refreshing ? 'opacity-75' : 'opacity-100'}`}
          aria-busy={refreshing}
        >
          <KpiCards kpis={dashboard.kpis} meta={dashboard.meta} />

          {Number(dashboard.kpis?.total_inspections || 0) === 0 ? (
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber/20 bg-amber-soft px-4 py-3 text-[11.5px] leading-relaxed text-amber">
              <span className="flex min-w-0 items-start gap-2">
                <AlertTriangle size={15} className="mt-0.5 shrink-0" />
                <span>
                  No inspections match the active date range and category filters. All metrics, charts and
                  activity below are empty for this selection.
                </span>
              </span>
              <button
                type="button"
                onClick={resetFilters}
                className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-amber/25 bg-white/70 px-2.5 py-1.5 text-[10.5px] font-semibold text-amber transition hover:bg-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-amber/25"
              >
                <RotateCcw size={12} /> Reset filters
              </button>
            </div>
          ) : null}

          <div className="grid grid-cols-1 gap-5 xl:grid-cols-3">
            <TrendsPanel trends={dashboard.trends} className="xl:col-span-2" />
            <DefectByCategoryCard distribution={dashboard.defect_distribution} />
          </div>

          <CategoryPerformance rows={dashboard.category_performance} meta={dashboard.meta} />

          <DefectByTypeCard distribution={dashboard.defect_distribution} />

          <ModelStats models={dashboard.model_stats} meta={dashboard.meta} />

          <RecentActivity
            rows={dashboard.recent}
            total={dashboard.kpis?.total_inspections}
            onOpenHistory={onOpenHistory}
          />
        </div>
      )}
    </div>
  );
}
