import React from 'react';
import {
  AlertTriangle,
  ArrowUpRight,
  CheckCircle2,
  ClipboardList,
  Clock3,
} from 'lucide-react';
import { Badge, EmptyState, Panel, PanelHeader } from './AnalyticsUi';
import {
  DECISION_STYLES,
  categoryColor,
  findingLabel,
  formatDateTime,
  formatNumber,
  pretty,
} from './analyticsUtils';

const TH_CLASS =
  'whitespace-nowrap px-2.5 py-2.5 text-left font-mono text-[8.5px] font-semibold uppercase tracking-[0.08em] text-muted';
const TD_CLASS = 'px-2.5 py-3 align-middle';

export default function RecentActivity({ rows = [], total, onOpenHistory, className = '' }) {
  return (
    <Panel className={className}>
      <PanelHeader
        icon={ClipboardList}
        title="Recent inspection activity"
        subtitle="Latest inspection records inside the active date and category filters."
        badge={<Badge tone="neutral">{rows.length} latest</Badge>}
      >
        {onOpenHistory ? (
          <button
            type="button"
            onClick={onOpenHistory}
            className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-line bg-white px-3 text-[11.5px] font-semibold text-ink-2 transition hover:border-cobalt/40 hover:text-cobalt focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cobalt/30"
          >
            Open inspection history <ArrowUpRight size={14} />
          </button>
        ) : null}
      </PanelHeader>

      {rows.length ? (
        <>
          <div className="overflow-x-auto rounded-xl border border-line-soft">
            <table className="w-full min-w-[820px] border-collapse text-left">
              <thead>
                <tr className="border-b border-line-soft bg-[#fafaf8]">
                  <th scope="col" className={TH_CLASS}>Inspection</th>
                  <th scope="col" className={TH_CLASS}>Timestamp</th>
                  <th scope="col" className={TH_CLASS}>Category</th>
                  <th scope="col" className={TH_CLASS}>Model</th>
                  <th scope="col" className={TH_CLASS}>Result</th>
                  <th scope="col" className={TH_CLASS}>Finding</th>
                  <th scope="col" className={TH_CLASS}>QC routing</th>
                  <th scope="col" className={TH_CLASS}>Score</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row, index) => {
                  const result =
                    row.inspection_result ||
                    (Number(row.defect_area_percent) > 0 ? 'Defective' : 'Normal');
                  const normal = result === 'Normal';
                  const qc = row.qc_decision || row.decision || '';
                  const isClassifier = row.model_id === 'classifier';
                  const finding = findingLabel({ ...row, inspection_result: result });
                  const score = Number(row.anomaly_score || 0);
                  const area = Number(row.defect_area_percent || 0);
                  const categoryIndex = Math.max(0, index);
                  return (
                    <tr
                      key={row.id}
                      className="border-b border-line-soft/70 text-[11.5px] text-ink-2 transition-colors last:border-b-0 hover:bg-[#fafaf8]"
                    >
                      <td className={TD_CLASS}>
                        <b className="block font-mono text-[11px] font-semibold text-ink">
                          VI-{String(row.id).padStart(5, '0')}
                        </b>
                        <small
                          className="mt-0.5 block max-w-[136px] truncate text-[10px] text-muted"
                          title={row.filename}
                        >
                          {row.filename}
                        </small>
                      </td>
                      <td className={`${TD_CLASS} whitespace-nowrap text-muted`}>
                        <span
                          className="inline-flex items-center gap-1.5"
                          title={row.created_at ? new Date(row.created_at).toLocaleString() : undefined}
                        >
                          <Clock3 size={12} className="shrink-0" />
                          {formatDateTime(row.created_at)}
                        </span>
                      </td>
                      <td className={`${TD_CLASS} whitespace-nowrap`}>
                        <span className="inline-flex items-center gap-1.5">
                          <span
                            className="h-2 w-2 shrink-0 rounded-full"
                            style={{ backgroundColor: categoryColor(row.category, categoryIndex) }}
                            aria-hidden="true"
                          />
                          {pretty(row.category)}
                        </span>
                      </td>
                      <td className={`${TD_CLASS} whitespace-nowrap`}>
                        <span className="rounded-md border border-line bg-paper px-2 py-1 text-[10.5px] font-medium text-ink-2">
                          {row.model || pretty(row.model_id)}
                        </span>
                      </td>
                      <td className={`${TD_CLASS} whitespace-nowrap`}>
                        <span
                          className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-semibold ${
                            normal
                              ? 'border-good/20 bg-good-soft text-good'
                              : 'border-orange/25 bg-orange-soft text-[#c2410c]'
                          }`}
                        >
                          {normal ? <CheckCircle2 size={11} /> : <AlertTriangle size={11} />}
                          {result}
                        </span>
                      </td>
                      <td className={TD_CLASS}>
                        <span
                          className={`${
                            finding === 'Unclassified' ? 'font-medium text-amber' : 'text-ink-2'
                          }`}
                        >
                          {finding}
                        </span>
                      </td>
                      <td className={`${TD_CLASS} whitespace-nowrap`}>
                        <span
                          className={`inline-flex rounded-full border px-2 py-0.5 text-[10px] font-semibold ${
                            DECISION_STYLES[qc] || 'border-line bg-paper text-ink-2'
                          }`}
                        >
                          {pretty(qc || '—')}
                        </span>
                      </td>
                      <td className={`${TD_CLASS} whitespace-nowrap`}>
                        <b className="block font-mono text-[11px] font-semibold text-ink">
                          {isClassifier ? `${(score * 100).toFixed(1)}%` : score.toFixed(3)}
                        </b>
                        <small className="mt-0.5 block text-[9.5px] text-muted">
                          {isClassifier ? 'confidence' : `area ${area.toFixed(2)}%`}
                        </small>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p className="mt-3 text-[10.5px] text-muted">
            {total != null && Number(total) > rows.length
              ? `Showing the ${rows.length} most recent of ${formatNumber(total)} inspections in the active window.`
              : `Showing all ${rows.length} recent inspection${rows.length === 1 ? '' : 's'} in the active window.`}
          </p>
        </>
      ) : (
        <EmptyState
          icon={ClipboardList}
          title="No recent inspections"
          hint="Completed inspections matching the active date range and categories will appear here."
        />
      )}
    </Panel>
  );
}
