import React from 'react';
import { ClipboardList, Clock3 } from 'lucide-react';

const pretty = s => (s || '').replaceAll('_', ' ').replace(/\b\w/g, c => c.toUpperCase());

export default function InspectionHistoryTable({ rows }) {
  if (!rows?.length) {
    return (
      <div className="empty-state">
        <ClipboardList size={28} />
        <b>No inspection records yet</b>
        <span>Completed inspections will appear here.</span>
      </div>
    );
  }

  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Inspection</th>
            <th>Category</th>
            <th>Model</th>
            <th>Result</th>
            <th>Score</th>
            <th>Area</th>
            <th>Severity</th>
            <th>QC routing</th>
            <th>Timestamp</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(r => {
            const result = r.inspection_result || (Number(r.defect_area_percent) > 0 ? 'Defective' : 'Normal');
            const qc = r.qc_decision || r.decision;
            const classifier = r.model_id === 'classifier';
            const stamp = new Date(r.created_at).toLocaleString(undefined, {
              month: 'short',
              day: 'numeric',
              hour: '2-digit',
              minute: '2-digit',
            });
            return (
              <tr key={r.id}>
                <td>
                  <b>VI-{String(r.id).padStart(5, '0')}</b>
                  <small className="table-sub">{r.filename}</small>
                </td>
                <td>{pretty(r.category)}</td>
                <td>
                  <span className="model-label">{r.model || pretty(r.model_id)}</span>
                </td>
                <td>
                  <span className={result === 'Defective' ? 'result-pill bad' : 'result-pill good'}>{result}</span>
                  {classifier && (
                    <small className="table-sub">{r.defect_type ? pretty(r.defect_type) : 'No label / uncertain'}</small>
                  )}
                </td>
                <td>{classifier ? `${(Number(r.anomaly_score) * 100).toFixed(1)}%` : Number(r.anomaly_score).toFixed(3)}</td>
                <td>{classifier ? '-' : `${Number(r.defect_area_percent).toFixed(2)}%`}</td>
                <td>{classifier ? '-' : pretty(r.severity)}</td>
                <td>
                  <span className={'decision decision-' + qc}>{pretty(qc)}</span>
                </td>
                <td>
                  <span className="date-cell" title={new Date(r.created_at).toLocaleString()}>
                    <Clock3 size={13} />
                    {stamp}
                  </span>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
