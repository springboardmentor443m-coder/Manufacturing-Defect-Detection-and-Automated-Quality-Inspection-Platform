import React from 'react';
import { Layers } from 'lucide-react';
import { Badge, EmptyState, Panel, PanelHeader } from './AnalyticsUi';
import {
  categoryColor,
  formatLatency,
  formatNumber,
  formatPercent,
  pretty,
  qualityTone,
} from './analyticsUtils';

const DESKTOP_COLS =
  'xl:grid-cols-[minmax(130px,1.1fr)_minmax(105px,0.7fr)_minmax(180px,1.4fr)_minmax(85px,0.6fr)_minmax(105px,0.75fr)_minmax(85px,0.6fr)]';

function defectRateClass(rate) {
  const n = Number(rate || 0);
  if (n >= 50) return 'text-danger';
  if (n >= 25) return 'text-amber';
  return 'text-good';
}

export default function CategoryPerformance({ rows = [], meta, className = '' }) {
  const topCategory = rows.reduce((best, row) => {
    if (!Number(row.total_inspections)) return best;
    if (!best || Number(row.quality_score) > Number(best.quality_score)) return row;
    return best;
  }, null);
  const showTop = rows.length > 1 && topCategory;

  return (
    <Panel className={className}>
      <PanelHeader
        icon={Layers}
        title="Category quality performance"
        subtitle="Side-by-side comparison of inspection outcomes, defect rate and quality score across product categories."
        badge={
          <Badge tone="neutral">
            {rows.length} {rows.length === 1 ? 'category' : 'categories'}
          </Badge>
        }
      >
        <div className="hidden items-center gap-3 text-[10.5px] text-muted sm:flex">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-sm bg-good" aria-hidden="true" /> Normal
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-sm bg-orange" aria-hidden="true" /> Defective
          </span>
        </div>
      </PanelHeader>

      {rows.length ? (
        <>
          <div
            className={`hidden gap-4 border-b border-line px-3 pb-2.5 font-mono text-[9px] font-semibold uppercase tracking-[0.1em] text-muted xl:grid ${DESKTOP_COLS}`}
          >
            <span>Category</span>
            <span>Inspections</span>
            <span>Outcome mix</span>
            <span>Defect rate</span>
            <span>Quality score</span>
            <span className="text-right">Avg latency</span>
          </div>

          <div>
            {rows.map((row, index) => {
              const total = Number(row.total_inspections || 0);
              const passRate = Math.max(0, Math.min(100, Number(row.pass_rate_percent || 0)));
              const defectRate = Math.max(0, Math.min(100, Number(row.defect_rate_percent || 0)));
              const tone = qualityTone(row.quality_score);
              const isTop = showTop && topCategory.category === row.category;
              return (
                <div
                  key={row.category}
                  className={`mt-2.5 grid grid-cols-2 gap-x-4 gap-y-3 rounded-xl border border-line-soft bg-[#fafaf8] p-3.5 xl:mt-0 xl:items-center xl:gap-4 xl:rounded-none xl:border-0 xl:border-b xl:border-line-soft xl:bg-transparent xl:px-3 xl:py-3.5 xl:last:border-b-0 ${DESKTOP_COLS}`}
                >
                  <div className="col-span-2 flex min-w-0 items-center justify-between gap-2 xl:col-span-1 xl:justify-start">
                    <span className="flex min-w-0 items-center gap-2">
                      <span
                        className="h-2.5 w-2.5 shrink-0 rounded-[3px]"
                        style={{ backgroundColor: categoryColor(row.category, index) }}
                        aria-hidden="true"
                      />
                      <span className="truncate text-[12.5px] font-semibold text-ink">
                        {pretty(row.category)}
                      </span>
                    </span>
                    {isTop ? (
                      <Badge tone="good" className="shrink-0">
                        Top quality
                      </Badge>
                    ) : null}
                  </div>

                  <div>
                    <span className="mb-1 block font-mono text-[8.5px] font-semibold uppercase tracking-[0.1em] text-muted xl:hidden">
                      Inspections
                    </span>
                    <b className="block font-display text-[17px] font-semibold leading-none tracking-[-0.03em] text-ink">
                      {formatNumber(total)}
                    </b>
                    <small className="mt-1 block text-[10px] text-muted">
                      {formatPercent(row.share_percent, 1)} of window
                    </small>
                  </div>

                  <div>
                    <span className="mb-1.5 block font-mono text-[8.5px] font-semibold uppercase tracking-[0.1em] text-muted xl:hidden">
                      Outcome mix
                    </span>
                    <div
                      className="flex h-2.5 w-full overflow-hidden rounded-full bg-[#eef0f5]"
                      role="img"
                      aria-label={`${pretty(row.category)}: ${row.normal_products} normal, ${row.defective_products} defective`}
                    >
                      {total ? (
                        <>
                          <span
                            className="block h-full bg-good transition-[width] duration-500"
                            style={{ width: `${passRate}%` }}
                          />
                          <span
                            className="block h-full bg-orange transition-[width] duration-500"
                            style={{ width: `${defectRate}%` }}
                          />
                        </>
                      ) : null}
                    </div>
                    <div className="mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-0.5 text-[10px] text-muted">
                      <span>
                        <b className="font-mono font-semibold text-good">{formatNumber(row.normal_products)}</b>{' '}
                        normal
                      </span>
                      <span>
                        <b className="font-mono font-semibold text-[#d9531e]">
                          {formatNumber(row.defective_products)}
                        </b>{' '}
                        defective
                      </span>
                    </div>
                  </div>

                  <div>
                    <span className="mb-1 block font-mono text-[8.5px] font-semibold uppercase tracking-[0.1em] text-muted xl:hidden">
                      Defect rate
                    </span>
                    <b
                      className={`block font-display text-[17px] font-semibold leading-none tracking-[-0.03em] ${defectRateClass(
                        defectRate
                      )}`}
                    >
                      {formatPercent(defectRate, 1)}
                    </b>
                    <small className="mt-1 block text-[10px] text-muted">
                      Pass {formatPercent(row.pass_rate_percent, 1)}
                    </small>
                  </div>

                  <div>
                    <span className="mb-1.5 block font-mono text-[8.5px] font-semibold uppercase tracking-[0.1em] text-muted xl:hidden">
                      Quality score
                    </span>
                    <span
                      className={`inline-flex items-baseline gap-1 rounded-lg px-2.5 py-1.5 font-mono text-[12px] font-semibold ${tone.bg} ${tone.text}`}
                      title="Outcome-weighted quality score out of 100"
                    >
                      {Number(row.quality_score || 0).toFixed(2)}
                      <small className="font-mono text-[8.5px] font-medium opacity-70">/100</small>
                    </span>
                  </div>

                  <div className="xl:text-right">
                    <span className="mb-1 block font-mono text-[8.5px] font-semibold uppercase tracking-[0.1em] text-muted xl:hidden">
                      Avg latency
                    </span>
                    <span className="font-mono text-[11px] font-medium text-ink-2">
                      {formatLatency(row.avg_latency_ms)}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>

          <p className="mt-4 text-[10.5px] leading-relaxed text-muted">
            Defect rate is the share of inspections not passing quality checks. Quality score weights QC
            outcomes (pass 100 · review 50 · rework 25 · reject 0). Categories with few inspections may be
            volatile.
            {meta?.filters?.categories?.length
              ? ' Only the selected categories are shown.'
              : ''}
          </p>
        </>
      ) : (
        <EmptyState
          icon={Layers}
          title="No category performance data"
          hint="No inspections match the active filters. Widen the date range or reset the category selection to compare categories."
        />
      )}
    </Panel>
  );
}
