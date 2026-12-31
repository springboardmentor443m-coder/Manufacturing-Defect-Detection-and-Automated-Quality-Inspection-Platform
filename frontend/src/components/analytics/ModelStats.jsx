import React from 'react';
import { Boxes, Info } from 'lucide-react';
import { Badge, EmptyState, Panel, PanelHeader } from './AnalyticsUi';
import {
  CHART_COLORS,
  MODEL_THEMES,
  formatLatency,
  formatModelScore,
  formatNumber,
  formatPercent,
} from './analyticsUtils';

function ModelCard({ model }) {
  const theme = MODEL_THEMES[model.model] || MODEL_THEMES.patchcore;
  const Icon = theme.icon;
  const total = Number(model.total_inspections || 0);
  const hasData = total > 0;
  const passRate = Math.max(0, Math.min(100, Number(model.pass_rate_percent || 0)));
  const defectRate = Math.max(0, Math.min(100, Number(model.defect_rate_percent || 0)));
  const isClassifier = model.model === 'classifier';
  const areaAvailable = !isClassifier && hasData && model.avg_defect_area_percent != null;

  return (
    <article className="relative overflow-hidden rounded-2xl border border-line bg-[#fdfdfc] p-4 transition duration-200 hover:-translate-y-0.5 hover:border-[#d6dbe9] hover:shadow-[0_2px_4px_rgba(16,24,40,0.035),0_20px_40px_-28px_rgba(16,24,40,0.3)] sm:p-5">
      <span
        className="absolute inset-x-0 top-0 h-[3px]"
        style={{ backgroundColor: theme.accent }}
        aria-hidden="true"
      />

      <div className="flex items-start justify-between gap-3">
        <div className="flex min-w-0 items-start gap-2.5">
          <span
            className={`grid h-9 w-9 shrink-0 place-items-center rounded-xl ${theme.iconBg} ${theme.iconText}`}
            aria-hidden="true"
          >
            <Icon size={17} />
          </span>
          <div className="min-w-0">
            <h4 className="font-display text-[13.5px] font-semibold leading-snug text-ink">
              {model.label}
            </h4>
            <p className="mt-0.5 text-[10.5px] leading-snug text-muted">{model.description}</p>
          </div>
        </div>
        <Badge tone="neutral">
          {formatNumber(total)} run{total === 1 ? '' : 's'}
        </Badge>
      </div>

      <div className="mt-5 flex items-end justify-between gap-4">
        <div>
          <p className="font-mono text-[9px] font-semibold uppercase tracking-[0.1em] text-muted">
            Total inspections
          </p>
          <strong className="mt-1 block font-display text-[29px] font-bold leading-none tracking-[-0.05em] text-ink">
            {hasData ? formatNumber(total) : '—'}
          </strong>
        </div>
        <div className="text-right">
          <p className="font-mono text-[9px] font-semibold uppercase tracking-[0.1em] text-muted">
            {model.score_label}
          </p>
          <b className="mt-1 block font-mono text-[14px] font-semibold text-ink">
            {hasData ? formatModelScore(model.model, model.avg_score) : '—'}
          </b>
        </div>
      </div>

      <div className="mt-4">
        <div className="flex h-2 overflow-hidden rounded-full bg-[#eef0f5]" aria-hidden="true">
          {hasData ? (
            <>
              <span
                className="block h-full transition-[width] duration-500"
                style={{ width: `${passRate}%`, backgroundColor: CHART_COLORS.good }}
              />
              <span
                className="block h-full transition-[width] duration-500"
                style={{ width: `${defectRate}%`, backgroundColor: CHART_COLORS.orange }}
              />
            </>
          ) : null}
        </div>
        {hasData ? (
          <div className="mt-2 flex flex-wrap items-center justify-between gap-x-3 gap-y-1 text-[10.5px] text-muted">
            <span>
              <b className="font-mono font-semibold text-good">{formatNumber(model.normal_products)}</b> normal ·{' '}
              {formatPercent(passRate, 1)} pass
            </span>
            <span>
              <b className="font-mono font-semibold text-[#d9531e]">
                {formatNumber(model.defective_products)}
              </b>{' '}
              defective · {formatPercent(defectRate, 1)}
            </span>
          </div>
        ) : (
          <p className="mt-2 text-[10.5px] text-muted">No inspections from this pipeline in the active window.</p>
        )}
      </div>

      <dl className="mt-4 grid grid-cols-3 gap-2 border-t border-line-soft pt-4">
        <div className="min-w-0">
          <dt className="font-mono text-[8.5px] font-semibold uppercase tracking-[0.08em] text-muted">
            Quality score
          </dt>
          <dd className="mt-1 font-mono text-[12.5px] font-semibold text-ink">
            {hasData ? Number(model.quality_score || 0).toFixed(2) : '—'}
          </dd>
        </div>
        <div className="min-w-0">
          <dt className="font-mono text-[8.5px] font-semibold uppercase tracking-[0.08em] text-muted">
            Avg latency
          </dt>
          <dd className="mt-1 font-mono text-[12.5px] font-semibold text-ink">
            {hasData ? formatLatency(model.avg_latency_ms) : '—'}
          </dd>
        </div>
        <div className="min-w-0">
          <dt className="font-mono text-[8.5px] font-semibold uppercase tracking-[0.08em] text-muted">
            {isClassifier ? 'Mask area' : 'Avg defect area'}
          </dt>
          <dd className="mt-1 font-mono text-[12.5px] font-semibold text-ink">
            {isClassifier
              ? 'N/A'
              : areaAvailable
                ? formatPercent(model.avg_defect_area_percent, 2)
                : '—'}
          </dd>
        </div>
      </dl>
    </article>
  );
}

export default function ModelStats({ models = [], meta, className = '' }) {
  return (
    <Panel className={className}>
      <PanelHeader
        icon={Boxes}
        title="Model inspection statistics"
        subtitle="Recorded inspection counts, outcomes and score summaries for each independent AI pipeline."
        badge={<Badge tone="cobalt">{models.length} pipelines</Badge>}
      />

      {models.length ? (
        <>
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
            {models.map((model) => (
              <ModelCard key={model.model} model={model} />
            ))}
          </div>
          <div className="mt-4 flex items-start gap-2 rounded-xl border border-line-soft bg-[#fafaf8] px-3 py-2.5 text-[10.5px] leading-relaxed text-muted">
            <Info size={14} className="mt-0.5 shrink-0 text-cobalt" />
            <p>
              <span className="font-semibold text-ink-2">Score note:</span>{' '}
              {meta?.score_caveat ||
                'Raw model scores are not calibrated probabilities. Track threshold validation per category and model before production use.'}
            </p>
          </div>
        </>
      ) : (
        <EmptyState
          icon={Boxes}
          title="No model statistics available"
          hint="Pipeline statistics appear once the backend reports inspection records."
        />
      )}
    </Panel>
  );
}
