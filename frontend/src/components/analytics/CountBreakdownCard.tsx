interface CountBreakdownCardProps {
  title: string;
  subtitle?: string;
  counts: Record<string, number>;
  formatKey?: (key: string) => string;
  emptyText?: string;
}

export function CountBreakdownCard({
  title,
  subtitle,
  counts,
  formatKey = (key) => key,
  emptyText = "No records available for the selected filters.",
}: CountBreakdownCardProps) {
  const entries = Object.entries(counts).sort((a, b) => b[1] - a[1]);
  const total = entries.reduce((sum, [, val]) => sum + val, 0);

  return (
    <section className="card">
      <div className="card-header">
        <div>
          <h3 className="card-title">{title}</h3>
          {subtitle && <p className="card-subtitle">{subtitle}</p>}
        </div>
        <span className="mono" style={{ color: "var(--text-muted)" }}>
          Total: {total}
        </span>
      </div>

      {entries.length === 0 ? (
        <p className="form-help" style={{ margin: 0 }}>
          {emptyText}
        </p>
      ) : (
        <div className="bar-list">
          {entries.map(([key, count]) => {
            const pct = total > 0 ? Math.round((count / total) * 100) : 0;
            return (
              <div key={key} className="bar-row">
                <div className="bar-row-head">
                  <span>{formatKey(key)}</span>
                  <span className="mono">
                    {count} ({pct}%)
                  </span>
                </div>
                <div
                  className="bar-track"
                  role="progressbar"
                  aria-valuenow={pct}
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-label={`${formatKey(key)}: ${count}`}
                >
                  <div className="bar-fill" style={{ width: `${pct}%` }} />
                </div>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
