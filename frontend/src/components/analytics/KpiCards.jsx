import React from 'react';
import { Activity, AlertTriangle, CheckCircle2, ClipboardList, Gauge, Info } from 'lucide-react';
import { formatNumber, formatPercent } from './analyticsUtils';

const CARD_SHADOW =
  'shadow-[0_1px_2px_rgba(16,24,40,0.035),0_16px_34px_-28px_rgba(16,24,40,0.28)]';

function clampPercent(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return 0;
  return Math.max(0, Math.min(100, n));
}

export default function KpiCards({ kpis, meta }) {
  const total = Number(kpis?.total_inspections || 0);
  const defective = Number(kpis?.defective_products || 0);
  const normal = Number(kpis?.normal_products || 0);
  const defectRate = Number(kpis?.defect_rate_percent || 0);
  const passRate = Number(kpis?.pass_rate_percent || 0);
  const qualityScore = Number(kpis?.quality_score || 0);
  const attention = Number(kpis?.review_count || 0) + Number(kpis?.rework_count || 0) + Number(kpis?.reject_count || 0);

  const cards = [
    {
      key: 'total',
      label: 'Total Inspections',
      value: formatNumber(total),
      icon: ClipboardList,
      iconClass: 'bg-[#eef0f4] text-ink-2',
      accent: '#343b4d',
      progress: total ? 100 : 0,
      chip: total ? `${formatNumber(total)} runs` : 'No records',
      sub: 'All recorded inspections in the active window',
    },
    {
      key: 'defective',
      label: 'Defective Products',
      value: formatNumber(defective),
      icon: AlertTriangle,
      iconClass: 'bg-orange-soft text-[#d9531e]',
      accent: '#ff6b2c',
      progress: defective ? Math.max(defectRate, 2) : 0,
      chip: formatPercent(defectRate, 1),
      sub: attention ? `${formatNumber(attention)} routed to review, rework or reject` : 'Flagged for quality review or rejection',
    },
    {
      key: 'normal',
      label: 'Normal Products',
      value: formatNumber(normal),
      icon: CheckCircle2,
      iconClass: 'bg-good-soft text-good',
      accent: '#0d9468',
      progress: normal ? Math.max(passRate, 2) : 0,
      chip: formatPercent(passRate, 1),
      sub: 'Inspections cleared with a pass decision',
    },
    {
      key: 'defectRate',
      label: 'Defect Rate',
      value: formatPercent(defectRate, 2),
      icon: Activity,
      iconClass: 'bg-amber-soft text-amber',
      accent: '#b56b0c',
      progress: defectRate,
      chip: total ? `${formatNumber(defective)} of ${formatNumber(total)}` : 'No records',
      sub: 'Defective share of inspections in view',
    },
    {
      key: 'quality',
      label: 'Quality Score',
      value: qualityScore.toFixed(2),
      icon: Gauge,
      iconClass: 'bg-cobalt-soft text-cobalt',
      accent: '#2f4bff',
      progress: total ? qualityScore : 0,
      chip: total ? 'out of 100' : 'No records',
      sub: 'Outcome-weighted average quality index',
    },
  ];

  return (
    <div className="space-y-3">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-6 min-[1400px]:grid-cols-5">
        {cards.map((card, index) => {
          const Icon = card.icon;
          const spanClass =
            index === 4
              ? 'sm:col-span-2 lg:col-span-3 min-[1400px]:col-span-1'
              : index >= 3
                ? 'lg:col-span-3 min-[1400px]:col-span-1'
                : 'lg:col-span-2 min-[1400px]:col-span-1';
          return (
            <article
              key={card.key}
              className={`group relative min-w-0 overflow-hidden rounded-2xl border border-line bg-white p-5 transition duration-200 hover:-translate-y-0.5 hover:border-[#d6dbe9] hover:shadow-[0_2px_4px_rgba(16,24,40,0.035),0_22px_44px_-26px_rgba(16,24,40,0.32)] ${spanClass} ${CARD_SHADOW}`}
            >
              <span
                className="absolute inset-x-0 top-0 h-[3px]"
                style={{ backgroundColor: card.accent }}
                aria-hidden="true"
              />
              <div className="flex items-start justify-between gap-2">
                <p className="min-w-0 pt-0.5 font-mono text-[9px] font-semibold uppercase leading-relaxed tracking-[0.1em] text-muted">
                  {card.label}
                </p>
                <span
                  className={`grid h-9 w-9 shrink-0 place-items-center rounded-xl ${card.iconClass}`}
                  aria-hidden="true"
                >
                  <Icon size={17} strokeWidth={2} />
                </span>
              </div>

              <strong className="mt-2 block font-display text-[30px] font-bold leading-none tracking-[-0.05em] text-ink">
                {card.value}
              </strong>

              <div className="mt-3 flex flex-wrap items-center gap-x-2 gap-y-1 text-[10.5px] leading-snug text-muted">
                <span className="rounded-full border border-line bg-paper px-2 py-0.5 font-mono text-[9.5px] font-semibold text-ink-2">
                  {card.chip}
                </span>
                <span>{card.sub}</span>
              </div>

              <div className="mt-4 h-1.5 overflow-hidden rounded-full bg-[#eef0f5]" aria-hidden="true">
                <div
                  className="h-full rounded-full transition-[width] duration-700 ease-out"
                  style={{
                    width: `${clampPercent(card.progress)}%`,
                    backgroundColor: card.accent,
                  }}
                />
              </div>
            </article>
          );
        })}
      </div>

      <div className="flex items-start gap-2 rounded-xl border border-line-soft bg-white/70 px-3.5 py-2.5 text-[10.5px] leading-relaxed text-muted">
        <Info size={14} className="mt-0.5 shrink-0 text-cobalt" />
        <p>
          <span className="font-semibold text-ink-2">Quality score method:</span>{' '}
          {(
            meta?.quality_score_formula ||
            'Outcome-weighted average: pass = 100, review/manual review = 50, rework = 25, reject = 0 across inspections in view.'
          ).replaceAll('manual_review', 'manual review')}
        </p>
      </div>
    </div>
  );
}
