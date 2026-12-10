import { useEffect, useState } from "react";
import "./App.css";

const API = "/api";

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);

  const [selectedModel, setSelectedModel] = useState("Bottle U-Net");

  const [analytics, setAnalytics] = useState({
    total_inspections: 0,
    decisions: {},
    average_defect_area_percentage: 0,
  });

  const [trends, setTrends] = useState([]);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [activePage, setActivePage] = useState("Dashboard");
  const [selectedInspection, setSelectedInspection] = useState(null);
  const [reportLoading, setReportLoading] = useState(false);

  async function loadDashboard() {
    try {
      const [
        analyticsResponse,
        historyResponse,
        trendsResponse,
      ] = await Promise.all([
        fetch(`${API}/analytics/overview`),
        fetch(`${API}/inspections?limit=50`),
        fetch(`${API}/analytics/trends?days=7`),
      ]);

      if (
        !analyticsResponse.ok ||
        !historyResponse.ok ||
        !trendsResponse.ok
      ) {
        throw new Error("Unable to load dashboard data.");
      }

      const analyticsData = await analyticsResponse.json();
      const historyData = await historyResponse.json();
      const trendsData = await trendsResponse.json();

      setAnalytics(analyticsData);
      setHistory(historyData.inspections || []);
      setTrends(trendsData.trends || []);
      setError("");
    } catch (err) {
      setError(
        "Backend connection unavailable. Make sure FastAPI is running."
      );
    }
  }

  useEffect(() => {
    loadDashboard();
  }, []);

  function handleFileChange(event) {
    const selected = event.target.files?.[0];

    if (!selected) return;

    if (preview) {
      URL.revokeObjectURL(preview);
    }

    setFile(selected);
    setPreview(URL.createObjectURL(selected));
    setResult(null);
    setSelectedInspection(null);
    setError("");
  }

  async function handleInspect() {
    if (!file) {
      setError("Please select a product image first.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const formData = new FormData();
      formData.append("file", file);
      formData.append("model", selectedModel);

      const response = await fetch(`${API}/inspections`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Inspection failed.");
      }

      setResult(data);
      await loadDashboard();
    } catch (err) {
      setError(err.message || "Unable to complete inspection.");
    } finally {
      setLoading(false);
    }
  }

  async function openInspection(id) {
    setReportLoading(true);
    setError("");
    setSelectedInspection(null);

    try {
      const response = await fetch(`${API}/inspections/${id}`);

      if (!response.ok) {
        throw new Error("Could not load inspection report.");
      }

      const data = await response.json();
      setSelectedInspection(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setReportLoading(false);
    }
  }

  function formatDate(value) {
    return new Date(value).toLocaleString();
  }

  function navigateTo(page) {
    setActivePage(page);
    setSelectedInspection(null);
    setError("");
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">VI</div>
          <div>
            <h2>VisionInspect</h2>
            <span>AI QUALITY SYSTEM</span>
          </div>
        </div>

        <div className="nav-label">WORKSPACE</div>

        {["Dashboard", "Inspection", "History"].map((page) => (
          <button
            key={page}
            className={`nav-item ${activePage === page ? "active" : ""}`}
            onClick={() => navigateTo(page)}
          >
            <span>
              {page === "Dashboard"
                ? "▦"
                : page === "Inspection"
                  ? "◎"
                  : "◷"}
            </span>
            {page}
          </button>
        ))}

        <div className="sidebar-bottom">
          <div className="system-status">
            <span className="status-dot"></span>
            <div>
              <strong>System ready</strong>
              <small>VisionInspect AI v3.0</small>
            </div>
          </div>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div>
            <p className="eyebrow">MANUFACTURING INTELLIGENCE</p>
            <h1>
              {selectedInspection
                ? "Inspection Report"
                : activePage}
            </h1>
          </div>

          <div className="topbar-right">
            <span className="live-indicator">
              <span className="status-dot"></span>
              Live system
            </span>
            <div className="user-avatar">VI</div>
          </div>
        </header>

        {error && <div className="error-message">{error}</div>}

        {reportLoading && (
          <div className="panel">
            Loading inspection report...
          </div>
        )}

        {/* DASHBOARD */}

        {activePage === "Dashboard" && !selectedInspection && (
          <>
            <section className="welcome-row">
              <div>
                <h2>Inspection overview</h2>
                <p>
                  Monitor AI-powered manufacturing quality inspections.
                </p>
              </div>

              <button
                className="primary-button"
                onClick={() => navigateTo("Inspection")}
              >
                + New inspection
              </button>
            </section>

            <section className="stats-grid">
              <StatCard
                label="Total inspections"
                value={analytics.total_inspections}
                note="All recorded inspections"
              />

              <StatCard
                label="Passed"
                value={analytics.decisions?.PASS || 0}
                note="No predicted regions"
              />

              <StatCard
                label="Needs review"
                value={analytics.decisions?.REVIEW || 0}
                note="Manual review required"
              />

              <StatCard
                label="Average defect area"
                value={`${analytics.average_defect_area_percentage || 0}%`}
                note="Across inspected images"
              />
            </section>

            {/* SEVEN-DAY INSPECTION TREND */}

            <section className="panel">
              <div className="panel-heading">
                <div>
                  <h2>Inspection trends</h2>
                  <p>Daily inspection activity over the last 7 days</p>
                </div>

                <span className="available-tag">Last 7 days</span>
              </div>

              {trends.length > 0 ? (
                <div
                  style={{
                    display: "grid",
                    gridTemplateColumns: "repeat(7, minmax(0, 1fr))",
                    gap: "14px",
                    marginTop: "24px",
                    alignItems: "end",
                  }}
                >
                  {trends.map((day) => {
                    const maxTotal = Math.max(
                      ...trends.map((item) => item.total_inspections),
                      1
                    );

                    const totalHeight =
                      day.total_inspections === 0
                        ? 4
                        : Math.max(
                          12,
                          (day.total_inspections / maxTotal) * 150
                        );

                    const passHeight =
                      day.total_inspections > 0
                        ? (day.passed / day.total_inspections) * totalHeight
                        : 0;

                    const reviewHeight =
                      day.total_inspections > 0
                        ? (day.review / day.total_inspections) * totalHeight
                        : 0;

                    return (
                      <div
                        key={day.date}
                        style={{
                          textAlign: "center",
                          minWidth: 0,
                        }}
                      >
                        <strong
                          style={{
                            display: "block",
                            marginBottom: "8px",
                            fontSize: "14px",
                          }}
                        >
                          {day.total_inspections}
                        </strong>

                        <div
                          title={`${day.passed} passed, ${day.review} need review`}
                          style={{
                            height: "150px",
                            display: "flex",
                            alignItems: "flex-end",
                            justifyContent: "center",
                            borderBottom: "1px solid #e5e7eb",
                          }}
                        >
                          <div
                            style={{
                              width: "min(34px, 75%)",
                              height: `${totalHeight}px`,
                              display: "flex",
                              flexDirection: "column",
                              overflow: "hidden",
                              borderRadius: "6px 6px 0 0",
                            }}
                          >
                            <div
                              style={{
                                height: `${reviewHeight}px`,
                                background: "#e6a23c",
                              }}
                            />

                            <div
                              style={{
                                height: `${passHeight}px`,
                                background: "#25a56a",
                              }}
                            />
                          </div>
                        </div>

                        <small
                          style={{
                            display: "block",
                            marginTop: "9px",
                            color: "#64748b",
                            fontSize: "11px",
                          }}
                        >
                          {new Date(
                            `${day.date}T00:00:00`
                          ).toLocaleDateString("en-IN", {
                            day: "2-digit",
                            month: "short",
                          })}
                        </small>

                        <small
                          style={{
                            display: "block",
                            marginTop: "5px",
                            color: "#64748b",
                            fontSize: "10px",
                          }}
                        >
                          {day.average_defect_area_percentage.toFixed(2)}%
                        </small>
                      </div>
                    );
                  })}
                </div>
              ) : (
                <div className="empty-table">
                  No trend data available.
                </div>
              )}

              <div
                style={{
                  display: "flex",
                  gap: "22px",
                  flexWrap: "wrap",
                  marginTop: "22px",
                  fontSize: "13px",
                  color: "#64748b",
                }}
              >
                <span>
                  <span style={legendDot("#25a56a")} />
                  Passed
                </span>

                <span>
                  <span style={legendDot("#e6a23c")} />
                  Needs review
                </span>
              </div>
            </section>

            {/* QUALITY ANALYTICS */}

            <section className="panel">
              <div className="panel-heading">
                <div>
                  <h2>Quality analytics</h2>
                  <p>Inspection decisions and defect distribution</p>
                </div>
              </div>

              <div
                style={{
                  display: "grid",
                  gridTemplateColumns:
                    "repeat(auto-fit, minmax(220px, 1fr))",
                  gap: "28px",
                  marginTop: "20px",
                }}
              >
                <div>
                  <h3 style={{ fontSize: "15px", marginBottom: "16px" }}>
                    Decision distribution
                  </h3>

                  <DecisionBar
                    label="Passed"
                    value={analytics.decisions?.PASS || 0}
                    total={analytics.total_inspections}
                    color="#25a56a"
                  />

                  <DecisionBar
                    label="Needs review"
                    value={analytics.decisions?.REVIEW || 0}
                    total={analytics.total_inspections}
                    color="#e6a23c"
                  />

                  <p
                    style={{
                      fontSize: "12px",
                      color: "#64748b",
                      marginTop: "14px",
                    }}
                  >
                    Based on all recorded inspections.
                  </p>
                </div>

                <div>
                  <h3 style={{ fontSize: "15px", marginBottom: "16px" }}>
                    Daily defect area
                  </h3>

                  {trends.map((day) => (
                    <div
                      key={day.date}
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        gap: "12px",
                        padding: "9px 0",
                        borderBottom: "1px solid #edf0f4",
                        fontSize: "13px",
                      }}
                    >
                      <span style={{ color: "#64748b" }}>
                        {new Date(
                          `${day.date}T00:00:00`
                        ).toLocaleDateString("en-IN", {
                          day: "2-digit",
                          month: "short",
                        })}
                      </span>

                      <strong>
                        {day.average_defect_area_percentage.toFixed(4)}%
                      </strong>
                    </div>
                  ))}
                </div>
              </div>
            </section>

            {/* RECENT INSPECTIONS */}

            <section className="panel">
              <div className="panel-heading">
                <div>
                  <h2>Recent inspections</h2>
                  <p>Latest inspection activity</p>
                </div>

                <button
                  className="text-button"
                  onClick={() => navigateTo("History")}
                >
                  View history →
                </button>
              </div>

              <InspectionTable
                history={history.slice(0, 8)}
                formatDate={formatDate}
                onSelect={openInspection}
              />
            </section>

            {/* ACTIVE MODELS */}

            <section className="panel model-panel">
              <div>
                <h2>Available AI models</h2>
                <p>Inspection engines currently available</p>
              </div>

              <div className="model-info">
                <div className="model-icon">AI</div>
                <div>
                  <strong>Bottle U-Net</strong>
                  <p>Semantic defect segmentation · Epoch 23</p>
                </div>
                <span className="available-tag">Available</span>
              </div>

              <div className="model-info">
                <div className="model-icon">AI</div>
                <div>
                  <strong>Bottle PatchCore</strong>
                  <p>ResNet18 feature-based anomaly detection</p>
                </div>
                <span className="available-tag">Available</span>
              </div>
            </section>
          </>
        )}

        {/* NEW INSPECTION */}

        {activePage === "Inspection" && !selectedInspection && (
          <>
            <section className="welcome-row">
              <div>
                <h2>New quality inspection</h2>
                <p>
                  Upload a manufacturing image to detect visible defects.
                </p>
              </div>
            </section>

            <section className="inspection-layout">
              <div className="panel upload-panel">
                <h2>Product image</h2>
                <p>Select a Bottle image for AI analysis.</p>

                <label className="upload-area">
                  {preview ? (
                    <img
                      src={preview}
                      alt="Selected product"
                      className="preview-image"
                    />
                  ) : (
                    <>
                      <div className="upload-icon">↑</div>
                      <strong>Choose an image to upload</strong>
                      <span>JPG, PNG or WEBP · Maximum 10 MB</span>
                    </>
                  )}

                  <input
                    type="file"
                    accept="image/png,image/jpeg,image/webp"
                    onChange={handleFileChange}
                    hidden
                  />
                </label>

                {file && (
                  <p className="selected-file">
                    Selected: {file.name}
                  </p>
                )}

                <div className="form-field">
                  <label>Product category</label>
                  <select value="Bottle" disabled>
                    <option value="Bottle">Bottle</option>
                  </select>
                  <small>
                    Other categories will be enabled when their models
                    are integrated.
                  </small>
                </div>

                <div className="form-field">
                  <label>AI model</label>
                  <select
                    value={selectedModel}
                    onChange={(event) =>
                      setSelectedModel(event.target.value)
                    }
                    disabled={loading}
                  >
                    <option value="Bottle U-Net">
                      Bottle U-Net — Segmentation
                    </option>

                    <option value="Bottle PatchCore">
                      Bottle PatchCore — Anomaly Detection
                    </option>
                  </select>

                  <small>
                    Select the AI model used for this inspection.
                  </small>
                </div>

                <button
                  className="primary-button inspect-button"
                  onClick={handleInspect}
                  disabled={!file || loading}
                >
                  {loading
                    ? "Analyzing image..."
                    : "Run AI inspection →"}
                </button>
              </div>

              <div className="panel result-panel">
                <h2>Inspection result</h2>
                <p>AI analysis and defect visualization</p>

                {!result ? (
                  <div className="empty-result">
                    <div className="empty-icon">◎</div>
                    <strong>No inspection results yet</strong>
                    <span>
                      Upload a product image and run an inspection
                      to see the results here.
                    </span>
                  </div>
                ) : (
                  <InspectionReport
                    report={result}
                    preview={preview}
                  />
                )}
              </div>
            </section>
          </>
        )}

        {/* HISTORY */}

        {activePage === "History" && !selectedInspection && (
          <section className="panel">
            <div className="panel-heading">
              <div>
                <h2>Inspection history</h2>
                <p>Previously recorded quality inspections</p>
              </div>

              <button
                className="text-button"
                onClick={loadDashboard}
              >
                Refresh ↻
              </button>
            </div>

            <InspectionTable
              history={history}
              formatDate={formatDate}
              onSelect={openInspection}
            />
          </section>
        )}

        {/* SELECTED HISTORICAL REPORT */}

        {selectedInspection && (
          <section className="panel historical-report">
            <div className="panel-heading">
              <div>
                <h2>Inspection details</h2>
                <p>
                  Saved inspection report and AI predictions
                </p>
              </div>

              <button
                className="text-button"
                onClick={() => setSelectedInspection(null)}
              >
                ← Back
              </button>
            </div>

            <InspectionReport
              report={selectedInspection}
              preview={null}
            />

            <div className="report-metadata">
              <h3>Inspection information</h3>

              <p>
                <strong>Filename:</strong>{" "}
                {selectedInspection.filename}
              </p>

              <p>
                <strong>Category:</strong>{" "}
                {selectedInspection.category}
              </p>

              <p>
                <strong>Model:</strong>{" "}
                {selectedInspection.model}
              </p>

              <p>
                <strong>Model epoch:</strong>{" "}
                {selectedInspection.model_epoch ?? "Not applicable"}
              </p>

              <p>
                <strong>Threshold:</strong>{" "}
                {selectedInspection.threshold}
              </p>

              <p>
                <strong>Inspection date:</strong>{" "}
                {formatDate(selectedInspection.created_at)}
              </p>

              <p>
                <strong>Inspection ID:</strong>{" "}
                {selectedInspection.inspection_id}
              </p>
            </div>

            <h3>Detected regions</h3>

            {selectedInspection.defect_regions?.length ? (
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Region</th>
                      <th>X</th>
                      <th>Y</th>
                      <th>Width</th>
                      <th>Height</th>
                      <th>Area (pixels)</th>
                    </tr>
                  </thead>

                  <tbody>
                    {selectedInspection.defect_regions.map(
                      (region, index) => (
                        <tr key={index}>
                          <td>{index + 1}</td>
                          <td>{region.x}</td>
                          <td>{region.y}</td>
                          <td>{region.width}</td>
                          <td>{region.height}</td>
                          <td>{region.area_pixels}</td>
                        </tr>
                      )
                    )}
                  </tbody>
                </table>
              </div>
            ) : (
              <p>No defect regions detected.</p>
            )}
          </section>
        )}

        <footer className="footer">
          VisionInspect AI · AI-Powered Manufacturing Defect Detection
        </footer>
      </main>
    </div>
  );
}


// STATISTICS CARD

function StatCard({ label, value, note }) {
  return (
    <div className="stat-card">
      <span>{label}</span>
      <strong>{value}</strong>
      <small>{note}</small>
    </div>
  );
}


// CHART LEGEND

function legendDot(color) {
  return {
    display: "inline-block",
    width: "9px",
    height: "9px",
    borderRadius: "50%",
    background: color,
    marginRight: "7px",
  };
}


// DECISION DISTRIBUTION BAR

function DecisionBar({ label, value, total, color }) {
  const percentage =
    total > 0 ? (value / total) * 100 : 0;

  return (
    <div style={{ marginBottom: "20px" }}>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          marginBottom: "8px",
          fontSize: "13px",
        }}
      >
        <span>{label}</span>
        <strong>
          {value} ({percentage.toFixed(1)}%)
        </strong>
      </div>

      <div
        style={{
          height: "10px",
          background: "#edf0f4",
          borderRadius: "10px",
          overflow: "hidden",
        }}
      >
        <div
          style={{
            width: `${percentage}%`,
            height: "100%",
            background: color,
            borderRadius: "10px",
            transition: "width 0.3s ease",
          }}
        />
      </div>
    </div>
  );
}


// INSPECTION REPORT VISUALIZATION

function InspectionReport({ report, preview }) {
  const artifacts = report.artifacts || {};

  const isPatchCore = report.model === "Bottle PatchCore";

  return (
    <div className="result-content">
      <button
        className="primary-button"
        onClick={() => window.print()}
        style={{ marginBottom: "20px" }}
      >
        Download Inspection Report PDF
      </button>

      <div className={`decision-banner ${report.decision.toLowerCase()}`}>
        <strong>{report.decision}</strong>
        <span>
          {report.decision === "REVIEW"
            ? "Manual inspection recommended"
            : "No predicted defect regions"}
        </span>
      </div>

      <div className="result-metrics">
        <div>
          <small>Defect area</small>
          <strong>{report.defect_area_percentage}%</strong>
        </div>

        <div>
          <small>Defect regions</small>
          <strong>{report.defect_regions?.length || 0}</strong>
        </div>

        <div>
          <small>Model</small>
          <strong>{report.model}</strong>
        </div>
      </div>

      <div className="visual-result">
        <h3>Original image</h3>

        <img
          src={preview || artifacts.original || ""}
          alt="Original product"
        />
      </div>

      <div className="visual-result">
        <h3>AI defect overlay</h3>

        <img
          src={artifacts.overlay || ""}
          alt="AI defect overlay"
        />
      </div>

      <div className="visual-result">
        <h3>Predicted defect mask</h3>

        <img
          src={artifacts.mask || ""}
          alt="Predicted defect mask"
        />
      </div>

      <div className="visual-result">
        <h3>
          {isPatchCore
            ? "PatchCore anomaly heatmap"
            : "U-Net defect probability heatmap"}
        </h3>

        <img
          src={artifacts.heatmap || ""}
          alt="AI heatmap"
        />
      </div>

      <p className="inspection-id">
        Inspection ID: {report.inspection_id}
      </p>
    </div>
  );
}


// INSPECTION HISTORY TABLE

function InspectionTable({ history, formatDate, onSelect }) {
  if (!history.length) {
    return (
      <div className="empty-table">
        No inspections recorded yet.
      </div>
    );
  }

  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            <th>Image</th>
            <th>Category</th>
            <th>Model</th>
            <th>Defect area</th>
            <th>Regions</th>
            <th>Decision</th>
            <th>Date</th>
          </tr>
        </thead>

        <tbody>
          {history.map((item) => (
            <tr
              key={item.id}
              onClick={() => onSelect(item.id)}
              className="clickable-row"
              title="Click to view inspection report"
            >
              <td>{item.filename}</td>
              <td>{item.category}</td>
              <td>{item.model}</td>
              <td>{item.defect_area_percentage}%</td>
              <td>{item.defect_regions}</td>

              <td>
                <span
                  className={`decision-tag ${item.decision.toLowerCase()}`}
                >
                  {item.decision}
                </span>
              </td>

              <td>{formatDate(item.created_at)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default App;