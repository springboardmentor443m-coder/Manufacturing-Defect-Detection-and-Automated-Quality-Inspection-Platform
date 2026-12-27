import React, { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { BarChart3, Filter, RotateCcw } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  CHART_COLORS,
  CustomChartTooltip,
  DECISION_CHART_COLORS,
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

export default function AnalyticsPage() {
  const navigate = useNavigate();
  const [overview, setOverview] = useState(null);
  const [modelsData, setModelsData] = useState(null);
  const [loading, setLoading] = useState(true);

  // Filters
  const [dateRange, setDateRange] = useState("all");
  const [modelFilter, setModelFilter] = useState("");
  const [decisionFilter, setDecisionFilter] = useState("");

  // Interactive legend state
  const [hiddenDailyKeys, setHiddenDailyKeys] = useState([]);
  const [hiddenUsageKeys, setHiddenUsageKeys] = useState([]);
  const [hiddenExpKeys, setHiddenExpKeys] = useState([]);

  const toggleKey = (setter) => (key) => {
    setter((prev) =>
      prev.includes(key) ? prev.filter((k) => k !== key) : [...prev, key]
    );
  };

  useEffect(() => {
    let active = true;
    setLoading(true);
    const params = {};
    const df = computeDateFrom(dateRange);
    if (df) params.date_from = df;
    if (modelFilter) params.model_name = modelFilter;
    if (decisionFilter) params.decision = decisionFilter;

    Promise.all([fetchAnalyticsOverview(params), fetchModelsInfo()])
      .then(([ov, md]) => {
        if (active) {
          setOverview(ov);
          setModelsData(md);
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });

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

  const dailySeriesData = useMemo(() => {
    return (overview?.daily_counts || []).map((d) => ({
      ...d,
      defective: (d.review || 0) + (d.rework || 0) + (d.reject || 0),
    }));
  }, [overview]);

  const decisionData = useMemo(() => {
    return Object.entries(overview?.decision_breakdown || {})
      .filter(([, value]) => value > 0)
      .map(([name, value]) => ({ name, value }));
  }, [overview]);

  const experimentalData = useMemo(() => {
    return (modelsData?.models || []).map((m) => ({
      name: m.name,
      imageAuroc: Number((m.experimental_metrics.image_auroc * 100).toFixed(2)),
      pixelAuroc: Number((m.experimental_metrics.pixel_auroc * 100).toFixed(2)),
      meanDice: Number((m.experimental_metrics.mean_dice * 100).toFixed(2)),
      imageFpr: Number((m.experimental_metrics.image_fpr * 100).toFixed(2)),
    }));
  }, [modelsData]);

  if (loading && !overview) {
    return (
      <div className="vi-card p-8 text-center text-sm text-[#64748B]">
        Loading analytics...
      </div>
    );
  }

  const dailySeries = [
    { key: "total", label: "Total Inspections", color: CHART_COLORS.blue },
    { key: "passed", label: "Passed", color: CHART_COLORS.green },
    { key: "defective", label: "Flagged / Defective", color: CHART_COLORS.red },
  ];

  const usageSeries = [
    { key: "count", label: "Runs", color: CHART_COLORS.blue },
    { key: "avg_inference_time_ms", label: "Avg Latency (ms)", color: CHART_COLORS.teal },
  ];

  const expSeries = [
    { key: "imageAuroc", label: "Image AUROC %", color: CHART_COLORS.blue },
    { key: "pixelAuroc", label: "Pixel AUROC %", color: CHART_COLORS.teal },
    { key: "meanDice", label: "Mean Dice %", color: CHART_COLORS.green },
    { key: "imageFpr", label: "Image FPR %", color: CHART_COLORS.red },
  ];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-[#0F172A]">Analytics</h1>
        <p className="text-sm text-[#64748B] mt-1">
          Live operational inspection statistics (from SQLite) alongside
          experimental Kaggle test-split benchmarks.
        </p>
      </div>

      {/* Filters */}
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

      {overview?.total_inspections === 0 ? (
        <div className="vi-card border-dashed p-10 text-center space-y-3">
          <BarChart3 className="h-10 w-10 text-[#94A3B8] mx-auto" />
          <div className="text-base font-semibold text-[#0F172A]">
            {hasFilters ? "No Matching Inspection Data" : "No Live Inspection Data Yet"}
          </div>
          <p className="text-sm text-[#64748B] max-w-md mx-auto">
            {hasFilters
              ? "No inspection records match your active filters. Reset filters to view all operational analytics."
              : "No live inspection records in the database yet. Run inspections to populate daily counts, decision breakdowns, and defect trends."}
          </p>
          {hasFilters && (
            <button
              type="button"
              onClick={resetFilters}
              className="vi-btn-secondary inline-flex items-center gap-1.5 px-4 py-2 text-xs"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Reset Filters
            </button>
          )}
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Daily Inspection & Defect Detection Trends */}
          <div className="vi-card vi-card-hover p-5">
            <h2 className="text-base font-semibold text-[#0F172A]">
              Daily Inspection & Defect Statistics
            </h2>
            <p className="text-xs text-[#64748B] mb-4">
              Click a point to explore records for that date, or toggle series below.
            </p>
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart
                  data={dailySeriesData}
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
                  {dailySeries.map(
                    (s) =>
                      !hiddenDailyKeys.includes(s.key) && (
                        <Line
                          key={s.key}
                          type="monotone"
                          dataKey={s.key}
                          name={s.label}
                          stroke={s.color}
                          strokeWidth={2.5}
                          dot={{ r: 4, strokeWidth: 2 }}
                          activeDot={{ r: 6, cursor: "pointer" }}
                          animationDuration={450}
                        />
                      )
                  )}
                </LineChart>
              </ResponsiveContainer>
            </div>
            <InteractiveLegend
              items={dailySeries}
              hiddenKeys={hiddenDailyKeys}
              onToggle={toggleKey(setHiddenDailyKeys)}
            />
          </div>

          {/* Inspection Decision Distribution */}
          <div className="vi-card vi-card-hover p-5 flex flex-col">
            <h2 className="text-base font-semibold text-[#0F172A]">
              Inspection Decision Distribution
            </h2>
            <p className="text-xs text-[#64748B] mb-4">
              Click any decision slice to filter Inspection History.
            </p>
            <div className="h-60 flex-1">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={decisionData}
                    dataKey="value"
                    nameKey="name"
                    cx="50%"
                    cy="50%"
                    innerRadius={52}
                    outerRadius={84}
                    paddingAngle={3}
                    animationDuration={450}
                    onClick={(entry) => {
                      if (entry?.name) {
                        navigate(`/history?decision=${encodeURIComponent(entry.name)}`);
                      }
                    }}
                    cursor="pointer"
                  >
                    {decisionData.map((entry) => (
                      <Cell
                        key={entry.name}
                        fill={DECISION_CHART_COLORS[entry.name] || CHART_COLORS.blue}
                      />
                    ))}
                  </Pie>
                  <Tooltip content={<CustomChartTooltip />} />
                </PieChart>
              </ResponsiveContainer>
            </div>
            <div className="flex flex-wrap justify-center gap-2 pt-2 text-xs">
              {decisionData.map((entry) => (
                <button
                  key={entry.name}
                  type="button"
                  onClick={() => navigate(`/history?decision=${encodeURIComponent(entry.name)}`)}
                  className="inline-flex items-center gap-1.5 rounded-full border border-[#E2E8F0] px-2.5 py-1 hover:bg-[#F1F5F9] text-[#1E293B]"
                >
                  <span
                    className="h-2.5 w-2.5 rounded-full"
                    style={{ backgroundColor: DECISION_CHART_COLORS[entry.name] || CHART_COLORS.blue }}
                  />
                  <span>{entry.name}:</span>
                  <span className="font-semibold">{entry.value}</span>
                </button>
              ))}
            </div>
          </div>

          {/* Product Category Distribution */}
          <div className="vi-card vi-card-hover p-5">
            <h2 className="text-base font-semibold text-[#0F172A]">
              Product Category Distribution
            </h2>
            <p className="text-xs text-[#64748B] mb-4">
              Click a category bar to view its inspection history.
            </p>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={overview.category_distribution}
                  onClick={(state) => {
                    if (state?.activeLabel) {
                      navigate(`/history?search=${encodeURIComponent(state.activeLabel)}`);
                    }
                  }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="category" tick={{ fontSize: 12, fill: "#64748B" }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 12, fill: "#64748B" }} />
                  <Tooltip content={<CustomChartTooltip />} />
                  <Bar
                    dataKey="count"
                    name="Inspections"
                    fill={CHART_COLORS.blue}
                    radius={[6, 6, 0, 0]}
                    cursor="pointer"
                    animationDuration={450}
                  >
                    {overview.category_distribution.map((entry, idx) => (
                      <Cell
                        key={entry.category}
                        fill={SERIES_PALETTE[idx % SERIES_PALETTE.length]}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Live Model Usage & Average Latency */}
          <div className="vi-card vi-card-hover p-5">
            <h2 className="text-base font-semibold text-[#0F172A]">
              Live Model Usage & Average Latency (ms)
            </h2>
            <p className="text-xs text-[#64748B] mb-4">
              Click a model bar to filter records by model, or toggle metrics below.
            </p>
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={overview.model_usage}
                  onClick={(state) => {
                    if (state?.activeLabel) {
                      navigate(`/history?model_name=${encodeURIComponent(state.activeLabel)}`);
                    }
                  }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="model_name" tick={{ fontSize: 12, fill: "#64748B" }} />
                  <YAxis tick={{ fontSize: 12, fill: "#64748B" }} />
                  <Tooltip content={<CustomChartTooltip />} />
                  {usageSeries.map(
                    (s) =>
                      !hiddenUsageKeys.includes(s.key) && (
                        <Bar
                          key={s.key}
                          dataKey={s.key}
                          name={s.label}
                          fill={s.color}
                          radius={[6, 6, 0, 0]}
                          cursor="pointer"
                          animationDuration={450}
                        />
                      )
                  )}
                </BarChart>
              </ResponsiveContainer>
            </div>
            <InteractiveLegend
              items={usageSeries}
              hiddenKeys={hiddenUsageKeys}
              onToggle={toggleKey(setHiddenUsageKeys)}
            />
          </div>
        </div>
      )}

      {/* Experimental Benchmark Section */}
      <div className="vi-card vi-card-hover p-5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-base font-semibold text-[#0F172A]">
            Experimental Model Evaluation Comparison (%)
          </h2>
          <span className="text-xs font-medium bg-[#FFFBEB] text-[#D97706] border border-[#FDE68A] px-2.5 py-1 rounded-full">
            Offline Custom Test Split — Not Live Production Stats
          </span>
        </div>
        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={experimentalData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
              <XAxis dataKey="name" tick={{ fontSize: 12, fill: "#64748B" }} />
              <YAxis domain={[0, 100]} tick={{ fontSize: 12, fill: "#64748B" }} />
              <Tooltip content={<CustomChartTooltip valueSuffix="%" />} />
              {expSeries.map(
                (s) =>
                  !hiddenExpKeys.includes(s.key) && (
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
          items={expSeries}
          hiddenKeys={hiddenExpKeys}
          onToggle={toggleKey(setHiddenExpKeys)}
        />
      </div>
    </div>
  );
}
