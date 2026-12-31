import React from 'react';
import { ChartNoAxesCombined } from 'lucide-react';

const PANEL_SHADOW =
  'shadow-[0_1px_2px_rgba(16,24,40,0.035),0_18px_38px_-30px_rgba(16,24,40,0.28)]';

export function Panel({ children, className = '' }) {
  return (
    <section
      className={`min-w-0 rounded-2xl border border-line bg-white p-4 sm:p-6 ${PANEL_SHADOW} ${className}`}
    >
      {children}
    </section>
  );
}

export function PanelHeader({ icon: Icon, title, subtitle, badge, children }) {
  return (
    <div className="mb-5 flex flex-col gap-3 lg:flex-row lg:items-start lg:justify-between">
      <div className="flex min-w-0 items-start gap-3">
        {Icon ? (
          <span className="mt-0.5 grid h-9 w-9 shrink-0 place-items-center rounded-xl border border-line bg-paper text-ink-2">
            <Icon size={17} />
          </span>
        ) : null}
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="font-display text-[16px] font-semibold leading-snug tracking-[-0.03em] text-ink">
              {title}
            </h3>
            {badge}
          </div>
          {subtitle ? (
            <p className="mt-1 text-[11.5px] leading-relaxed text-muted">{subtitle}</p>
          ) : null}
        </div>
      </div>
      {children ? (
        <div className="flex shrink-0 flex-wrap items-center gap-2">{children}</div>
      ) : null}
    </div>
  );
}

const BADGE_TONES = {
  neutral: 'border-line bg-paper text-ink-2',
  cobalt: 'border-cobalt/20 bg-cobalt-soft text-cobalt',
  good: 'border-good/20 bg-good-soft text-good',
  orange: 'border-orange/25 bg-orange-soft text-[#c2410c]',
  amber: 'border-amber/20 bg-amber-soft text-amber',
  danger: 'border-danger/20 bg-danger-soft text-danger',
};

export function Badge({ children, tone = 'neutral', className = '' }) {
  return (
    <span
      className={`inline-flex items-center gap-1 whitespace-nowrap rounded-full border px-2 py-0.5 font-mono text-[9px] font-semibold uppercase tracking-[0.08em] ${
        BADGE_TONES[tone] || BADGE_TONES.neutral
      } ${className}`}
    >
      {children}
    </span>
  );
}

export function EmptyState({ icon: Icon = ChartNoAxesCombined, title, hint, action, className = '' }) {
  return (
    <div
      className={`flex min-h-[190px] flex-col items-center justify-center gap-2 rounded-xl border border-dashed border-line bg-[#fafaf8] px-5 py-8 text-center ${className}`}
    >
      <span className="grid h-11 w-11 place-items-center rounded-xl border border-line bg-white text-muted">
        <Icon size={20} />
      </span>
      <b className="font-display text-[13.5px] font-semibold text-ink">{title}</b>
      {hint ? <span className="max-w-[320px] text-[11.5px] leading-relaxed text-muted">{hint}</span> : null}
      {action}
    </div>
  );
}

export function SegmentedControl({ options, value, onChange, ariaLabel }) {
  return (
    <div
      role="group"
      aria-label={ariaLabel}
      className="inline-flex flex-wrap rounded-xl border border-line bg-paper p-1"
    >
      {options.map((opt) => {
        const active = opt.value === value;
        return (
          <button
            key={opt.value}
            type="button"
            aria-pressed={active}
            onClick={() => onChange(opt.value)}
            className={`rounded-lg px-2.5 py-1.5 text-[11px] font-semibold transition-all duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cobalt/30 ${
              active
                ? 'bg-white text-ink shadow-[0_1px_2px_rgba(16,24,40,0.09)]'
                : 'text-muted hover:text-ink'
            }`}
          >
            {opt.label}
          </button>
        );
      })}
    </div>
  );
}
