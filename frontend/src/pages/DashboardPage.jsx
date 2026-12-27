import React, { useEffect, useMemo, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import {
  Activity,
  AlertCircle,
  ArrowRight,
  CheckCircle2,
  Eye,
  Filter,
  RotateCcw,
  ScanSearch,
  ShieldAlert,
  XCircle,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import DecisionBadge from "../components/DecisionBadge";
import {
  CHART_COLORS,
  CustomChartTooltip,
  InteractiveLegend,
  SERIES_PALETTE,
} from "../components/ChartHelpers";
import { fetchAnalyticsOverview, fetchModelsInfo } from "../api/client";

function computeDateFrom(rangeKey) {
  if (!rangeKey || rangeKey === "all") return undefined;
  const days = rangeKey === "7d" ? 7 : 30;
  const d = new Date();
  d.setDate(d.getDate() - days);
  return d.toISOString();
}

export default function DashboardPage() {
  const navigate = useNavigate();
  const [overview, setOverview] = useState(null);
  const [modelsData, setModelsData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  // Operational filters
  const [dateRange, setDateRange] = useState("all");
  const [modelFilter, setModelFilter] = useState("");
  const [decisionFilter, setDecisionFilter] = useState("");

  // Interactive legend toggles
  const [hiddenTrendKeys, setHiddenTrendKeys] = useState([]);
  const [hiddenBenchmarkKeys, setHiddenBenchmarkKeys] = useState([]);

  const toggleKey = (setter) => (key) => {
    setter((prev) =>
      prev.includes(key) ? prev.filter((k) => k !== key) : [...prev, key]
    );
  };

  useEffect(() => {
    let active = true;
    async function load() {
      setLoading(true);
      setError("");
      try {
        const params = {};
        const df = computeDateFrom(dateRange);
        if (df) params.date_from = df;
        if (modelFilter) params.model_name = modelFilter;
        if (decisionFilter) params.decision = decisionFilter;

        const [ov, md] = await Promise.all([
          fetchAnalyticsOverview(params),
          fetchModelsInfo(),
        ]);
        if (active) {
          setOverview(ov);
          setModelsData(md);
        }
      } catch (err) {
        if (active) {
          setError(
            err.response?.data?.detail ||
              "Could not load dashboard metrics from the backend API."
          );
        }
      } finally {
        if (active) setLoading(false);
      }
    }
    load();
    return () => {
      active = false;
    };
  }, [dateRange, modelFilter, decisionFilter]);

  const hasFilters = dateRange !== "all" || Boolean(modelFilter) || Boolean(decisionFilter);

  const resetFilters = () => {
    setDateRange("all");
    setModelFilter("");
    setDecisionFilter("");
  };

  const experimentalComparison = useMemo(() => {
    return (modelsData?.models || []).map((m) => ({
      name: m.name,
      imageAuroc: Number((m.experimental_metrics.image_auroc * 100).toFixed(2)),
      pixelAuroc: Number((m.experimental_metrics.pixel_auroc * 100).toFixed(2)),
      meanDice: Number((m.experimental_metrics.mean_dice * 100).toFixed(2)),
    }));
  }, [modelsData]);

  if (loading && !overview) {
    return (
      <div className="space-y-6">
        <div className="h-8 w-56 bg-[#E2E8F0] rounded animate-pulse" />
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
          {Array.from({ length: 5 }).map((_, i) => (
            <div key={i} className="h-28 vi-card animate-pulse" />
          ))}
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="rounded-xl bg-[#FEF2F2] border border-[#FECACA] p-5 flex items-start gap-3 text-[#DC2626]">
        <AlertCircle className="h-5 w-5 shrink-0 mt-0.5" />
        <div>
          <h2 className="font-semibold">Backend Connection Error</h2>
          <p className="text-sm mt-1">{error}</p>
        </div>
      </div>
    );
  }

  const total = overview?.total_inspections ?? 0;
  const kpis = [
    {
      label: "Total Inspections",
      value: total,
      icon: Activity,
      accent: "text-[#0284C7] bg-[#E0F2FE]",
    },
    {
      label: "Passed Products",
      value: overview?.passed_count ?? 0,
      icon: CheckCircle2,
      accent: "text-[#059669] bg-[#ECFDF5]",
    },
    {
      label: "Requiring Review",
      value: (overview?.review_count ?? 0) + (overview?.rework_count ?? 0),
      icon: Eye,
      accent: "text-[#D97706] bg-[#FFFBEB]",
    },
    {
      label: "Rejected Products",
      value: overview?.reject_count ?? 0,
      icon: XCircle,
      accent: "text-[#DC2626] bg-[#FEF2F2]",
    },
    {
      label: "Defect Detection Rate",
      value: `${overview?.defect_detection_rate ?? 0}%`,
      icon: ShieldAlert,
      accent: "text-[#0D9488] bg-[#CCFBF1]",
    },
  ];

  const trendSeries = [
    { key: "passed", label: "PASS", color: CHART_COLORS.green },
    { key: "review", label: "REVIEW", color: CHART_COLORS.orange },
    { key: "rework", label: "REWORK", color: CHART_COLORS.purple },
    { key: "reject", label: "REJECT", color: CHART_COLORS.red },
  ];

  const benchmarkSeries = [
    { key: "imageAuroc", label: "Image AUROC %", color: CHART_COLORS.blue },
    { key: "pixelAuroc", label: "Pixel AUROC %", color: CHART_COLORS.teal },
    { key: "meanDice", label: "Mean Dice %", color: CHART_COLORS.purple },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-[#0F172A]">
            Inspection Overview
          </h1>
          <p className="text-sm text-[#64748B] mt-1">
            Live operational metrics from stored SQLite inspection records.
          </p>
        </div>
        <Link
          to="/inspect"
          className="vi-btn-primary inline-flex items-center gap-2 px-4 py-2.5 text-sm shadow-sm self-start"
        >
          <ScanSearch className="h-4 w-4" />
          New Inspection
        </Link>
      </div>

      {/* Interactive Filters */}
      <div className="vi-card p-3.5 flex flex-wrap items-center gap-3">
        <div className="flex items-center gap-1.5 text-xs font-semibold text-[#64748B] px-1">
          <Filter className="h-3.5 w-3.5 text-[#0284C7]" />
          <span>Filters:</span>
        </div>
        <select
          value={dateRange}
          onChange={(e) => setDateRange(e.target.value)}
          className="vi-input px-3 py-1.5 text-xs font-medium"
          aria-label="Date range filter"
        >
          <option value="all">All Time</option>
          <option value="7d">Last 7 Days</option>
          <option value="30d">Last 30 Days</option>
        </select>

        <select
          value={modelFilter}
          onChange={(e) => setModelFilter(e.target.value)}
          className="vi-input px-3 py-1.5 text-xs font-medium"
          aria-label="Model filter"
        >
          <option value="">All Models</option>
          <option value="patchcore">PatchCore</option>
          <option value="unet">U-Net</option>
        </select>

        <select
          value={decisionFilter}
          onChange={(e) => setDecisionFilter(e.target.value)}
          className="vi-input px-3 py-1.5 text-xs font-medium"
          aria-label="Decision filter"
        >
          <option value="">All Decisions</option>
          <option value="PASS">PASS</option>
          <option value="REVIEW">REVIEW</option>
          <option value="REWORK">REWORK</option>
          <option value="REJECT">REJECT</option>
        </select>

        {hasFilters && (
          <button
            type="button"
            onClick={resetFilters}
            className="vi-btn-secondary inline-flex items-center gap-1 px-2.5 py-1.5 text-xs ml-auto"
          >
            <RotateCcw className="h-3 w-3" />
            Reset
          </button>
        )}
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
        {kpis.map(({ label, value, icon: Icon, accent }) => (
          <div
            key={label}
            className="vi-card vi-card-hover p-4 flex items-start justify-between"
          >
            <div>
              <p className="text-xs font-semibold text-[#64748B] uppercase tracking-wider">
                {label}
              </p>
              <p className="text-2xl font-bold text-[#0F172A] mt-2 tabular-nums">
                {value}
              </p>
            </div>
            <div className={`p-2.5 rounded-xl ${accent}`}>
              <Icon className="h-5 w-5" />
            </div>
          </div>
        ))}
      </div>

      {/* Empty State or Operational Charts */}
      {total === 0 ? (
        <div className="vi-card border-dashed p-10 text-center space-y-3">
          <ScanSearch className="h-10 w-10 text-[#94A3B8] mx-auto" />
          <h2 className="text-lg font-semibold text-[#0F172A]">
            {hasFilters ? "No Matching Inspection Records" : "No Inspection Records Yet"}
          </h2>
          <p className="text-sm text-[#64748B] max-w-md mx-auto">
            {hasFilters
              ? "No stored inspections match the selected filters. Try adjusting or resetting your filter criteria."
              : "All dashboard counts and trends are computed strictly from real stored inspections. Run your first bottle inspection to populate live charts and activity."}
          </p>
          <div className="pt-2">
            {hasFilters ? (
              <button
                type="button"
                onClick={resetFilters}
                className="vi-btn-secondary inline-flex items-center gap-2 px-4 py-2 text-sm"
              >
                <RotateCcw className="h-4 w-4" />
                Reset Filters
              </button>
            ) : (
              <Link
                to="/inspect"
                className="vi-btn-primary inline-flex items-center gap-2 px-4 py-2 text-sm"
              >
                Start First Inspection <ArrowRight className="h-4 w-4" />
              </Link>
            )}
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          <div className="lg:col-span-2 vi-card vi-card-hover p-5">
            <div className="flex items-center justify-between mb-3">
              <div>
                <h2 className="text-base font-semibold text-[#0F172A]">
                  Daily Inspection Trends
                </h2>
                <p className="text-xs text-[#64748B]">
                  Click a bar to inspect records from that date, or toggle legend items.
                </p>
              </div>
            </div>
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={overview.daily_counts}
                  onClick={(state) => {
                    if (state?.activeLabel) {
                      navigate(`/history?date_from=${state.activeLabel}&date_to=${state.activeLabel}`);
                    }
                  }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="date" tick={{ fontSize: 12, fill: "#64748B" }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 12, fill: "#64748B" }} />
                  <Tooltip content={<CustomChartTooltip />} />
                  {trendSeries.map(
                    (s) =>
                      !hiddenTrendKeys.includes(s.key) && (
                        <Bar
                          key={s.key}
                          dataKey={s.key}
                          name={s.label}
                          fill={s.color}
                          stackId="a"
                          radius={[2, 2, 0, 0]}
                          cursor="pointer"
                          animationDuration={450}
                        />
                      )
                  )}
                </BarChart>
              </ResponsiveContainer>
            </div>
            <InteractiveLegend
              items={trendSeries}
              hiddenKeys={hiddenTrendKeys}
              onToggle={toggleKey(setHiddenTrendKeys)}
            />
          </div>

          <div className="vi-card vi-card-hover p-5 flex flex-col">
            <div className="mb-3">
              <h2 className="text-base font-semibold text-[#0F172A]">
                Product Category Distribution
              </h2>
              <p className="text-xs text-[#64748B]">
                Click a segment to view matching history.
              </p>
            </div>
            <div className="h-56 flex-1">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={overview.category_distribution}
                    dataKey="count"
                    nameKey="category"
                    cx="50%"
                    cy="50%"
                    innerRadius={48}
                    outerRadius={80}
                    paddingAngle={3}
                    animationDuration={450}
                    onClick={(entry) => {
                      if (entry?.category) {
                        navigate(`/history?search=${encodeURIComponent(entry.category)}`);
                      }
                    }}
                    cursor="pointer"
                  >
                    {overview.category_distribution.map((entry, idx) => (
                      <Cell
                        key={entry.category}
                        fill={SERIES_PALETTE[idx % SERIES_PALETTE.length]}
                      />
                    ))}
                  </Pie>
                  <Tooltip content={<CustomChartTooltip />} />
                </PieChart>
              </ResponsiveContainer>
            </div>
            <div className="flex flex-wrap justify-center gap-3 pt-2 text-xs text-[#1E293B]">
              {overview.category_distribution.map((entry, idx) => (
                <button
                  key={entry.category}
                  type="button"
                  onClick={() => navigate(`/history?search=${encodeURIComponent(entry.category)}`)}
                  className="inline-flex items-center gap-1.5 rounded-full border border-[#E2E8F0] px-2.5 py-1 hover:bg-[#F1F5F9] capitalize"
                >
                  <span
                    className="h-2.5 w-2.5 rounded-full"
                    style={{ backgroundColor: SERIES_PALETTE[idx % SERIES_PALETTE.length] }}
                  />
                  <span>{entry.category}:</span>
                  <span className="font-semibold">{entry.count}</span>
                </button>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Experimental Benchmark Comparison + Recent Activity */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="vi-card vi-card-hover p-5">
          <div className="flex items-center justify-between mb-1">
            <h2 className="text-base font-semibold text-[#0F172A]">
              Model Benchmark Comparison (%)
            </h2>
            <span className="text-[11px] font-medium text-[#0369A1] bg-[#E0F2FE] px-2.5 py-0.5 rounded-full">
              Custom Test Split
            </span>
          </div>
          <p className="text-xs text-[#64748B] mb-4">
            Experimental MVTec AD bottle test-split evaluation (not production guarantees).
          </p>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={experimentalComparison}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="name" tick={{ fontSize: 12, fill: "#64748B" }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 12, fill: "#64748B" }} />
                <Tooltip content={<CustomChartTooltip valueSuffix="%" />} />
                {benchmarkSeries.map(
                  (s) =>
                    !hiddenBenchmarkKeys.includes(s.key) && (
                      <Bar
                        key={s.key}
                        dataKey={s.key}
                        name={s.label}
                        fill={s.color}
                        radius={[4, 4, 0, 0]}
                        animationDuration={450}
                      />
                    )
                )}
              </BarChart>
            </ResponsiveContainer>
          </div>
          <InteractiveLegend
            items={benchmarkSeries}
            hiddenKeys={hiddenBenchmarkKeys}
            onToggle={toggleKey(setHiddenBenchmarkKeys)}
          />
        </div>

        <div className="vi-card vi-card-hover p-5">
          <div className="flex items-center justify-between mb-4">
            <h2 className="text-base font-semibold text-[#0F172A]">
              Recent Inspection Activity
            </h2>
            <Link
              to="/history"
              className="text-xs font-semibold text-[#0284C7] hover:text-[#0369A1]"
            >
              View All
            </Link>
          </div>
          {overview?.recent_inspections?.length ? (
            <div className="divide-y divide-[#F1F5F9]">
              {overview.recent_inspections.slice(0, 5).map((item) => (
                <Link
                  key={item.id}
                  to={`/results/${item.id}`}
                  className="py-3 flex items-center justify-between hover:bg-[#F1F5F9] px-2 -mx-2 rounded-lg transition-colors"
                >
                  <div>
                    <div className="text-sm font-medium text-[#0F172A]">
                      {item.original_filename || item.id}
                    </div>
                    <div className="text-xs text-[#64748B]">
                      {item.category} &bull; {item.model_name.toUpperCase()} &bull;{" "}
                      {item.defect_area_px} px
                    </div>
                  </div>
                  <DecisionBadge decision={item.decision} />
                </Link>
              ))}
            </div>
          ) : (
            <p className="text-sm text-[#64748B] py-8 text-center">
              No recent inspections recorded for the selected filters.
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
