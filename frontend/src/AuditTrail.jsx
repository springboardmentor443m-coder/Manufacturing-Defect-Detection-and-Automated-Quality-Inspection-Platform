import React from 'react'

export default function AuditTrail({events,team}) {
  const names = Object.fromEntries(team.map(user => [user.id,user.name]))
  return <section className="panel">
    <div className="panel-heading"><div><h3>Recent audit events</h3><p>Supervisor decisions and role changes</p></div></div>
    {events.length ? <div className="table-wrap"><table><thead><tr><th>When</th><th>Actor</th><th>Action</th><th>Change</th></tr></thead><tbody>
      {events.slice(0,20).map(event => <tr key={event.id}>
        <td>{new Date(event.created_at).toLocaleString()}</td>
        <td>{names[event.actor_id] || event.actor_id}</td>
        <td>{event.action === 'role_changed' ? 'Role changed' : 'Inspection reviewed'}</td>
        <td>{event.detail.from} → {event.detail.to}</td>
      </tr>)}
    </tbody></table></div> : <p>No audit events yet.</p>}
  </section>
}
