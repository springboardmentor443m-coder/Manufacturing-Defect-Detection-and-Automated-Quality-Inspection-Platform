import React, { useEffect, useState } from 'react'
import { api } from '../services/api'

export default function Dashboard() {
  const [summary, setSummary] = useState(null);
  const [inspections, setInspections] = useState([]);
  const [error, setError] = useState('');

  useEffect(() => {
    api.dashboard().then(setSummary).catch(e=>setError('Failed to load dashboard'));
    api.inspections().then(setInspections).catch(()=>{});
  }, []);

  if (error) return <div className="error">{error}</div>;
  if (!summary) return <div>Loading dashboard...</div>;

  return (
    <div>
      <h2>Inspection Dashboard</h2>
      <div className="cards">
        <div className="card"><div>Total Inspections</div><h3>{summary.total_inspections}</h3></div>
        <div className="card"><div>Pass Rate</div><h3>{summary.pass_rate}%</h3></div>
        <div className="card"><div>Fail / Review</div><h3>{summary.failed} / {summary.review}</h3></div>
        <div className="card"><div>Critical</div><h3>{summary.critical_defects}</h3></div>
      </div>
      <div className="panel">
        <h3>Defect Types</h3>
        {summary.defect_types?.length ? (
          <ul>{summary.defect_types.map(d => <li key={d.type}>{d.type}: {d.count}</li>)}</ul>
        ) : <div>No defect data yet.</div>}
      </div>
      <div className="panel">
        <h3>Recent Inspections</h3>
        <table>
          <thead><tr><th>ID</th><th>Image</th><th>Decision</th><th>Severity</th><th>Status</th></tr></thead>
          <tbody>
            {inspections.map(i => (
              <tr key={i.id}>
                <td>{i.id}</td><td>{i.image_id}</td><td>{i.decision || '-'}</td>
                <td>{i.overall_severity_level ? <span className={`badge ${i.overall_severity_level}`}>{i.overall_severity_level} ({i.overall_severity_score})</span> : '-'}</td>
                <td>{i.status}</td>
              </tr>
            ))}
            {!inspections.length && <tr><td colSpan="5">No inspections yet.</td></tr>}
          </tbody>
        </table>
      </div>
    </div>
  );
}
