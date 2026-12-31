import React, { useMemo, useState } from 'react';
import { ChartPie, Info, ShieldCheck } from 'lucide-react';
import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from 'recharts';
import { Badge, EmptyState, Panel, PanelHeader } from './AnalyticsUi';
import {
  CHART_COLORS,
  categoryColor,
  formatNumber,
  formatPercent,
  pretty,
} from './analyticsUtils';

function CategoryTooltip({ active, payload }) {
  if (!active || !payload?.length) return null;
  const row = payload[0].payload;
  return (
    <div className="min-w-[150px] rounded-xl border border-line bg-white p-2.5 shadow-[0_12px_28px_rgba(16,24,40,0.14)]">
      <p className="font-display text-[12px] font-semibold text-ink">{pretty(row.category)}</p>
      <div className="mt-1.5 flex items-center justify-between gap-4 text-[11px]">
        <span className="text-muted">Defects</span>
        <b className="font-mono text-[10.5px] font-semibold text-ink">{formatNumber(row.count)}</b>
      </div>
      <div className="mt-1 flex items-center justify-between gap-4 text-[11px]">
        <span className="text-muted">Share</span>
        <b className="font-mono text-[10.5px] font-semibold text-ink">{formatPercent(row.share_percent, 1)}</b>
      </div>
    </div>
  );
}

export function DefectByCategoryCard({ distribution, className = '' }) {
  const [activeIndex, setActiveIndex] = useState(null);
  const rows = distribution?.by_category || [];
  const totalDefects = Number(distribution?.total_defective_products || 0);
  const activeRow = activeIndex != null ? rows[activeIndex] : null;

  return (
    <Panel className={`flex flex-col ${className}`}>
      <PanelHeader
        icon={ChartPie}
        title="Defects by category"
        subtitle="Product categories contributing the most defective findings."
        badge={
          <Badge tone={totalDefects ? 'orange' : 'neutral'}>
            {formatNumber(totalDefects)} defect{totalDefects === 1 ? '' : 's'}
          </Badge>
        }
      />

      {rows.length ? (
        <>
          <div className="relative mx-auto h-[215px] w-full max-w-[260px]">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={rows}
                  dataKey="count"
                  nameKey="category"
                  cx="50%"
                  cy="50%"
                  innerRadius="64%"
                  outerRadius="90%"
                  startAngle={90}
                  endAngle={-270}
                  paddingAngle={rows.length > 1 ? 2 : 0}
                  stroke="#ffffff"
                  strokeWidth={2}
                  onMouseEnter={(_, index) => setActiveIndex(index)}
                  onMouseLeave={() => setActiveIndex(null)}
                  isAnimationActive
                  animationDuration={650}
                >
                  {rows.map((row, index) => (
                    <Cell
                      key={row.category}
                      fill={categoryColor(row.category, index)}
                      opacity={activeIndex == null || activeIndex === index ? 1 : 0.38}
                      style={{ transition: 'opacity 160ms ease', outline: 'none', cursor: 'default' }}
                    />
                  ))}
                </Pie>
                <Tooltip content={<CategoryTooltip />} />
              </PieChart>
            </ResponsiveContainer>

            <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center px-12 text-center">
              <span className="max-w-full truncate font-mono text-[9px] font-semibold uppercase tracking-[0.1em] text-muted">
                {activeRow ? pretty(activeRow.category) : 'Total defects'}
              </span>
              <b className="mt-1 font-display text-[27px] font-bold leading-none tracking-[-0.05em] text-ink">
                {activeRow ? formatNumber(activeRow.count) : formatNumber(totalDefects)}
              </b>
              <span className="mt-1.5 text-[10px] leading-tight text-muted">
                {activeRow
                  ? `${formatPercent(activeRow.share_percent, 1)} of defects`
                  : `${rows.length} ${rows.length === 1 ? 'category' : 'categories'} affected`}
              </span>
            </div>
          </div>

          <div className="mt-4 space-y-0.5">
            {rows.map((row, index) => (
              <div
                key={row.category}
                onMouseEnter={() => setActiveIndex(index)}
                onMouseLeave={() => setActiveIndex(null)}
                className={`flex items-center justify-between gap-3 rounded-lg px-2 py-1.5 transition-colors ${
                  activeIndex === index ? 'bg-paper' : ''
                }`}
              >
                <span className="flex min-w-0 items-center gap-2">
                  <span
                    className="h-2.5 w-2.5 shrink-0 rounded-[3px]"
                    style={{ backgroundColor: categoryColor(row.category, index) }}
                    aria-hidden="true"
                  />
                  <span className="truncate text-[11.5px] font-medium text-ink-2">{pretty(row.category)}</span>
                </span>
                <span className="flex shrink-0 items-center gap-2.5">
                  <b className="font-mono text-[11px] font-semibold text-ink">{formatNumber(row.count)}</b>
                  <span className="w-11 text-right font-mono text-[9.5px] text-muted">
                    {formatPercent(row.share_percent, 1)}
                  </span>
                </span>
              </div>
            ))}
          </div>

          <p className="mt-4 text-[10.5px] leading-relaxed text-muted">
            Share is calculated from defective products only, not total inspections. Hover a slice for category detail.
          </p>
        </>
      ) : (
        <EmptyState
          icon={ShieldCheck}
          title="No defects in this window"
          hint="Every inspection matching the active filters passed, or no inspections were recorded for this selection."
          className="min-h-[300px]"
        />
      )}
    </Panel>
  );
}

function buildDefectTypeRows(rows = []) {
  const grouped = new Map();
  rows.forEach((row) => {
    const raw = String(row.defect_type || '').trim();
    const unclassified = !raw || raw === 'unclassified' || !row.defect_name;
    const key = unclassified ? '__unclassified__' : raw;
    if (!grouped.has(key)) {
      grouped.set(key, {
        key,
        label: unclassified ? 'Unclassified / pending review' : pretty(row.defect_name || raw),
        category: unclassified ? null : row.category,
        unclassified,
        count: 0,
        share_percent: 0,
      });
    }
    const entry = grouped.get(key);
    entry.count += Number(row.count || 0);
    entry.share_percent += Number(row.share_percent || 0);
  });
  return [...grouped.values()].sort((a, b) => b.count - a.count || a.label.localeCompare(b.label));
}

const MAX_VISIBLE_ROWS = 7;

export function DefectByTypeCard({ distribution, className = '' }) {
  const allRows = useMemo(
    () => buildDefectTypeRows(distribution?.by_defect_type || []),
    [distribution]
  );
  const totalDefects = Number(distribution?.total_defective_products || 0);

  const visibleRows = useMemo(() => {
    if (allRows.length <= MAX_VISIBLE_ROWS) return allRows;
    const head = allRows.slice(0, MAX_VISIBLE_ROWS - 1);
    const rest = allRows.slice(MAX_VISIBLE_ROWS - 1);
    return [
      ...head,
      {
        key: '__other__',
        label: `Other defect types (${rest.length})`,
        category: null,
        isOther: true,
        count: rest.reduce((sum, item) => sum + item.count, 0),
        share_percent: rest.reduce((sum, item) => sum + item.share_percent, 0),
      },
    ];
  }, [allRows]);

  return (
    <Panel className={`flex flex-col ${className}`}>
      <PanelHeader
        icon={ChartPie}
        title="Defects by type"
        subtitle="Semantic defect classes assigned by the ResNet18 classifier versus unclassified findings."
        badge={
          <Badge tone={totalDefects ? 'amber' : 'neutral'}>
            {formatNumber(totalDefects)} total defect{totalDefects === 1 ? '' : 's'}
          </Badge>
        }
      />

      {allRows.length ? (
        <>
          <div className="space-y-4">
            {visibleRows.map((item, index) => {
              const isUnclassified = item.unclassified || item.isOther;
              const color = item.isOther
                ? CHART_COLORS.slate
                : item.unclassified
                  ? CHART_COLORS.amber
                  : categoryColor(item.category, index);
              return (
                <div key={item.key} className="group">
                  <div className="mb-1.5 flex items-baseline justify-between gap-3">
                    <div className="flex min-w-0 flex-wrap items-baseline gap-x-2 gap-y-0.5">
                      <span className="text-[12px] font-semibold text-ink" title={item.label}>
                        {item.label}
                      </span>
                      {item.category ? (
                        <span className="text-[10px] text-muted">{pretty(item.category)}</span>
                      ) : null}
                    </div>
                    <div className="flex shrink-0 items-baseline gap-2.5">
                      <b className="font-mono text-[11.5px] font-semibold text-ink">
                        {formatNumber(item.count)}
                      </b>
                      <span className="w-11 text-right font-mono text-[9.5px] text-muted">
                        {formatPercent(item.share_percent, 1)}
                      </span>
                    </div>
                  </div>
                  <div className="h-2.5 overflow-hidden rounded-full bg-[#f0f1f5]">
                    <div
                      className="h-full rounded-full transition-[width] duration-700 ease-out"
                      style={{
                        width: `${Math.min(100, Math.max(item.count ? 1.5 : 0, item.share_percent))}%`,
                        backgroundColor: color,
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          <div className="mt-5 flex items-start gap-2 rounded-xl border border-line-soft bg-[#fafaf8] px-3 py-2.5 text-[10.5px] leading-relaxed text-muted">
            <Info size={14} className="mt-0.5 shrink-0 text-amber" />
            <p>
              <span className="font-semibold text-ink-2">Unclassified findings</span> are anomaly detections
              or uncertain classifier outputs that did not receive a confident semantic defect label. They
              remain routed to manual review. Bars show each type&apos;s share of all defective products.
            </p>
          </div>
        </>
      ) : (
        <EmptyState
          icon={ShieldCheck}
          title="No defects to classify"
          hint="Defect type distribution appears when inspections are flagged as defective in the selected window."
        />
      )}
    </Panel>
  );
}
