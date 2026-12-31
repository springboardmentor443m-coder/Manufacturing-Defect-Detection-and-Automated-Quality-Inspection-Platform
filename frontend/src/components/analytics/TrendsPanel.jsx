import React, { useState } from 'react';
import { ChartNoAxesCombined } from 'lucide-react';
import {
  Bar,
  CartesianGrid,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Badge, EmptyState, Panel, PanelHeader, SegmentedControl } from './AnalyticsUi';
import {
  CHART_COLORS,
  formatDate,
  formatNumber,
  formatPercent,
} from './analyticsUtils';

const GRANULARITIES = [
  { value: 'daily', label: 'Daily' },
  { value: 'weekly', label: 'Weekly' },
  { value: 'monthly', label: 'Monthly' },
];

const MODES = [
  { value: 'volume', label: 'Volume' },
  { value: 'quality', label: 'Quality' },
];

const GRANULARITY_LABELS = { daily: 'Daily', weekly: 'Weekly', monthly: 'Monthly' };

function TooltipRow({ color, label, value, line = false }) {
  return (
    <div className="flex items-center justify-between gap-5">
      <span className="flex items-center gap-1.5 text-muted">
        {line ? (
          <span className="inline-block h-[3px] w-3 rounded-full" style={{ backgroundColor: color }} />
        ) : (
          <span className="inline-block h-2 w-2 rounded-sm" style={{ backgroundColor: color }} />
        )}
        {label}
      </span>
      <b className="font-mono text-[10.5px] font-semibold text-ink">{value}</b>
    </div>
  );
}

function TrendTooltip({ active, payload }) {
  if (!active || !payload?.length) return null;
  const row = payload[0].payload;
  const sameDay = row.start_date === row.end_date;
  const rangeText = sameDay
    ? formatDate(row.start_date)
    : `${formatDate(row.start_date, { month: 'short', day: 'numeric' })} – ${formatDate(row.end_date, {
        month: 'short',
        day: 'numeric',
        year: 'numeric',
      })}`;

  return (
    <div className="min-w-[208px] rounded-xl border border-line bg-white p-3 shadow-[0_14px_32px_rgba(16,24,40,0.14)]">
      <p className="font-display text-[12px] font-semibold text-ink">{row.label}</p>
      <p className="mt-0.5 text-[10px] text-muted">{rangeText}</p>
      <div className="mt-2.5 space-y-1.5 text-[11px]">
        <TooltipRow color={CHART_COLORS.cobalt} label="Total inspections" value={formatNumber(row.inspections)} />
        <TooltipRow color={CHART_COLORS.good} label="Normal products" value={formatNumber(row.normal_products)} />
        <TooltipRow color={CHART_COLORS.orange} label="Defective products" value={formatNumber(row.defective_products)} />
        <div className="my-1.5 h-px bg-line-soft" />
        <TooltipRow color={CHART_COLORS.orange} label="Defect rate" value={formatPercent(row.defect_rate_percent, 2)} line />
        <TooltipRow
          color={CHART_COLORS.cobalt}
          label="Quality score"
          value={Number(row.quality_score || 0).toFixed(2)}
          line
        />
      </div>
    </div>
  );
}

function LegendItem({ color, label, line = false }) {
  return (
    <span className="inline-flex items-center gap-1.5">
      {line ? (
        <span className="inline-block h-[3px] w-3.5 rounded-full" style={{ backgroundColor: color }} />
      ) : (
        <span className="inline-block h-2 w-2 rounded-sm" style={{ backgroundColor: color }} />
      )}
      {label}
    </span>
  );
}

const axisTick = { fontSize: 10, fill: CHART_COLORS.axis };
const gridStroke = CHART_COLORS.grid;

export default function TrendsPanel({ trends, className = '' }) {
  const [granularity, setGranularity] = useState('daily');
  const [mode, setMode] = useState('volume');

  const series = trends?.[granularity] || [];
  const hasData = series.length > 0;

  return (
    <Panel className={`flex flex-col ${className}`}>
      <PanelHeader
        icon={ChartNoAxesCombined}
        title="Inspection trends"
        subtitle="Inspection volume, defect mix and quality performance over time. Switch granularity and chart mode."
        badge={<Badge tone="cobalt">{GRANULARITY_LABELS[granularity]} view</Badge>}
      >
        <SegmentedControl
          options={GRANULARITIES}
          value={granularity}
          onChange={setGranularity}
          ariaLabel="Trend granularity"
        />
      </PanelHeader>

      <div className="mb-3 flex flex-wrap items-center justify-between gap-2.5">
        <SegmentedControl options={MODES} value={mode} onChange={setMode} ariaLabel="Trend chart mode" />
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[10.5px] text-muted">
          {mode === 'volume' ? (
            <>
              <LegendItem color={CHART_COLORS.good} label="Normal" />
              <LegendItem color={CHART_COLORS.orange} label="Defective" />
              <LegendItem color={CHART_COLORS.cobalt} label="Defect rate %" line />
            </>
          ) : (
            <>
              <LegendItem color={CHART_COLORS.cobalt} label="Quality score" line />
              <LegendItem color={CHART_COLORS.orange} label="Defect rate %" line />
            </>
          )}
        </div>
      </div>

      {hasData ? (
        <>
          <div
            className="h-[290px] w-full min-w-0 sm:h-[310px]"
            role="img"
            aria-label={`${GRANULARITY_LABELS[granularity]} inspection trend chart in ${mode} mode`}
          >
            <ResponsiveContainer width="100%" height="100%">
              {mode === 'volume' ? (
                <ComposedChart data={series} margin={{ top: 10, right: 0, left: -10, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 5" vertical={false} stroke={gridStroke} />
                  <XAxis
                    dataKey="label"
                    tick={axisTick}
                    axisLine={false}
                    tickLine={false}
                    interval="preserveStartEnd"
                    minTickGap={16}
                    tickMargin={8}
                  />
                  <YAxis
                    yAxisId="left"
                    allowDecimals={false}
                    tick={axisTick}
                    axisLine={false}
                    tickLine={false}
                    width={38}
                  />
                  <YAxis
                    yAxisId="right"
                    orientation="right"
                    domain={[0, 100]}
                    ticks={[0, 25, 50, 75, 100]}
                    tickFormatter={(value) => `${value}%`}
                    tick={axisTick}
                    axisLine={false}
                    tickLine={false}
                    width={40}
                  />
                  <Tooltip
                    content={<TrendTooltip />}
                    cursor={{ fill: 'rgba(47, 75, 255, 0.05)' }}
                  />
                  <Bar
                    yAxisId="left"
                    dataKey="normal_products"
                    name="Normal"
                    stackId="outcome"
                    fill={CHART_COLORS.good}
                    maxBarSize={46}
                    radius={[0, 0, 0, 0]}
                  />
                  <Bar
                    yAxisId="left"
                    dataKey="defective_products"
                    name="Defective"
                    stackId="outcome"
                    fill={CHART_COLORS.orange}
                    maxBarSize={46}
                    radius={[6, 6, 0, 0]}
                  />
                  <Line
                    yAxisId="right"
                    type="monotone"
                    dataKey="defect_rate_percent"
                    name="Defect rate"
                    stroke={CHART_COLORS.cobalt}
                    strokeWidth={2.4}
                    dot={{ r: 3.5, fill: CHART_COLORS.cobalt, stroke: '#ffffff', strokeWidth: 2 }}
                    activeDot={{ r: 5.5, stroke: '#ffffff', strokeWidth: 2 }}
                    connectNulls
                  />
                </ComposedChart>
              ) : (
                <ComposedChart data={series} margin={{ top: 10, right: 8, left: -8, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 5" vertical={false} stroke={gridStroke} />
                  <XAxis
                    dataKey="label"
                    tick={axisTick}
                    axisLine={false}
                    tickLine={false}
                    interval="preserveStartEnd"
                    minTickGap={16}
                    tickMargin={8}
                  />
                  <YAxis
                    domain={[0, 100]}
                    ticks={[0, 25, 50, 75, 100]}
                    tickFormatter={(value) => `${value}%`}
                    tick={axisTick}
                    axisLine={false}
                    tickLine={false}
                    width={42}
                  />
                  <Tooltip content={<TrendTooltip />} cursor={{ stroke: '#dfe4f4', strokeWidth: 1 }} />
                  <Line
                    type="monotone"
                    dataKey="quality_score"
                    name="Quality score"
                    stroke={CHART_COLORS.cobalt}
                    strokeWidth={2.6}
                    dot={{ r: 3.5, fill: CHART_COLORS.cobalt, stroke: '#ffffff', strokeWidth: 2 }}
                    activeDot={{ r: 5.5, stroke: '#ffffff', strokeWidth: 2 }}
                  />
                  <Line
                    type="monotone"
                    dataKey="defect_rate_percent"
                    name="Defect rate"
                    stroke={CHART_COLORS.orange}
                    strokeWidth={2.4}
                    dot={{ r: 3.5, fill: CHART_COLORS.orange, stroke: '#ffffff', strokeWidth: 2 }}
                    activeDot={{ r: 5.5, stroke: '#ffffff', strokeWidth: 2 }}
                  />
                </ComposedChart>
              )}
            </ResponsiveContainer>
          </div>
          <p className="mt-2 text-[10.5px] leading-relaxed text-muted">
            {GRANULARITY_LABELS[granularity]} buckets are built from inspection timestamps in the active
            window. Hover for period totals; empty periods are retained between recorded dates.
          </p>
        </>
      ) : (
        <EmptyState
          icon={ChartNoAxesCombined}
          title="No inspection trends for this window"
          hint="No inspections match the active date range and category filters. Widen the dates, include more categories or reset the filters."
          className="min-h-[300px]"
        />
      )}
    </Panel>
  );
}
