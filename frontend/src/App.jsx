
import { useState, useEffect } from "react";
import jsPDF from "jspdf";
import {
  Activity, ShieldCheck, LayoutDashboard, ScanSearch,
  History, Settings, Bell, Search, UploadCloud, Image,
  CheckCircle2, AlertTriangle, Cpu, Layers, Zap,
  ArrowUpRight, Clock3, ChevronRight, X, LoaderCircle,
  Trash2, Filter, Download
} from "lucide-react";
import "./App.css";

const API_URL = "http://127.0.0.1:8000";

const models = [
  "U-Net ResNet34",
  "DeepLabV3+ ResNet50",
  "DeepLabV3+ ResNet101",
  "SegFormer-B2",
  "PatchCore ResNet18"
];

function App() {
  const [category, setCategory] = useState("cable");
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const [history, setHistory] = useState(() => {
    try {
      return JSON.parse(localStorage.getItem("visionAI_history")) || [];
    } catch {
      return [];
    }
  });

  const [searchTerm, setSearchTerm] = useState("");
  const [filterCategory, setFilterCategory] = useState("all");
  const [filterDecision, setFilterDecision] = useState("all");
  const [dragging, setDragging] = useState(false);

  useEffect(() => {
    localStorage.setItem("visionAI_history", JSON.stringify(history));
  }, [history]);

  const totalInspections = history.length;
  const approvedCount = history.filter(item => item.decision === "OK").length;
  const defectCount = history.filter(item => item.decision === "DEFECT").length;

  const defectRate = totalInspections
    ? ((defectCount / totalInspections) * 100).toFixed(1)
    : "0.0";

  const filteredHistory = history.filter(item => {
    const matchesSearch =
      item.filename.toLowerCase().includes(searchTerm.toLowerCase()) ||
      item.category.toLowerCase().includes(searchTerm.toLowerCase());

    const matchesCategory =
      filterCategory === "all" || item.category === filterCategory;

    const matchesDecision =
      filterDecision === "all" || item.decision === filterDecision;

    return matchesSearch && matchesCategory && matchesDecision;
  });

  const navigateTo = id => {
    document.getElementById(id)?.scrollIntoView({
      behavior: "smooth",
      block: "start"
    });
  };

  const selectFile = selected => {
    if (!selected) return;

    if (!selected.type.startsWith("image/")) {
      setError("Please select a valid image file.");
      return;
    }

    if (preview) URL.revokeObjectURL(preview);

    setFile(selected);
    setPreview(URL.createObjectURL(selected));
    setResult(null);
    setError("");
  };

  const inspectImage = async () => {
    if (!file) {
      setError("Upload an image before starting inspection.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const formData = new FormData();
      formData.append("file", file);

      const response = await fetch(
        `${API_URL}/inspect?category=${category}`,
        {
          method: "POST",
          body: formData
        }
      );

      if (!response.ok) {
        const details = await response.json();
        throw new Error(details.detail || "Inspection failed.");
      }

      const data = await response.json();
      setResult(data);

      const record = {
        id: Date.now(),
        category: data.category,
        decision: data.decision,
        score: data.anomaly_score,
        threshold: data.threshold,
        filename: file.name,
        time: new Date().toISOString()
      };

      setHistory(previous => [record, ...previous]);

    } catch (err) {
      setError(
        err.message.includes("Failed to fetch")
          ? "Cannot connect to the AI server. Make sure FastAPI is running."
          : err.message
      );
    } finally {
      setLoading(false);
    }
  };

  // Generate a downloadable PDF inspection report.
  const downloadReport = async () => {
    if (!result || !file || !preview) return;

    try {
      const doc = new jsPDF({
        orientation: "portrait",
        unit: "mm",
        format: "a4"
      });

      const pageWidth = doc.internal.pageSize.getWidth();
      const margin = 16;
      const heatmapData = `data:image/png;base64,${result.heatmap}`;

      // Convert uploaded image into a PDF-compatible JPEG.
      const originalImageData = await new Promise((resolve, reject) => {
        const image = new window.Image();

        image.onload = () => {
          const canvas = document.createElement("canvas");
          canvas.width = image.naturalWidth;
          canvas.height = image.naturalHeight;

          const context = canvas.getContext("2d");
          context.drawImage(image, 0, 0);

          resolve(canvas.toDataURL("image/jpeg", 0.92));
        };

        image.onerror = () => {
          reject(new Error("Could not prepare the uploaded image."));
        };

        image.src = preview;
      });

      // Header
      doc.setFillColor(9, 22, 42);
      doc.rect(0, 0, pageWidth, 38, "F");

      doc.setTextColor(255, 255, 255);
      doc.setFont("helvetica", "bold");
      doc.setFontSize(19);
      doc.text("VISION AI", margin, 17);

      doc.setFontSize(9);
      doc.setFont("helvetica", "normal");
      doc.text("INDUSTRIAL DEFECT INSPECTION REPORT", margin, 25);
      doc.text(`Generated: ${new Date().toLocaleString()}`, margin, 32);

      // Inspection summary
      doc.setTextColor(30, 42, 60);
      doc.setFont("helvetica", "bold");
      doc.setFontSize(14);
      doc.text("Inspection Summary", margin, 51);

      const isApproved = result.decision === "OK";
      const decisionText = isApproved
        ? "PRODUCT APPROVED"
        : "DEFECT DETECTED";

      if (isApproved) {
        doc.setFillColor(226, 247, 237);
        doc.setTextColor(20, 125, 75);
      } else {
        doc.setFillColor(255, 235, 232);
        doc.setTextColor(180, 55, 45);
      }

      doc.roundedRect(
        margin, 57, pageWidth - margin * 2, 19, 3, 3, "F"
      );

      doc.setFont("helvetica", "bold");
      doc.setFontSize(12);
      doc.text(decisionText, margin + 6, 69);

      // Inspection details
      doc.setTextColor(45, 58, 76);
      doc.setFontSize(10);

      const details = [
        ["Product category", result.category.toUpperCase()],
        ["Image filename", file.name],
        [
          "Anomaly score (not probability)",
          `${(result.anomaly_score * 100).toFixed(2)}%`
        ],
        [
          "Decision threshold",
          `${(result.threshold * 100).toFixed(2)}%`
        ],
        ["Models used", `${result.models_used || 5} models`]
      ];

      let y = 88;

      details.forEach(([label, value]) => {
        doc.setFont("helvetica", "bold");
        doc.text(`${label}:`, margin, y);

        doc.setFont("helvetica", "normal");
        const lines = doc.splitTextToSize(String(value), 105);
        doc.text(lines, margin + 58, y);

        y += Math.max(8, lines.length * 5);
      });

      // Original image and heatmap
      doc.setFont("helvetica", "bold");
      doc.setFontSize(13);
      doc.setTextColor(30, 42, 60);
      doc.text("Visual Inspection Evidence", margin, y + 8);

      const imageY = y + 15;
      const imageWidth = 84;
      const imageHeight = 66;

      doc.setFontSize(9);
      doc.setTextColor(90, 103, 120);

      doc.text("ORIGINAL IMAGE", margin, imageY);
      doc.text("AI ANOMALY HEATMAP", margin + 94, imageY);

      doc.addImage(
        originalImageData,
        "JPEG",
        margin,
        imageY + 4,
        imageWidth,
        imageHeight,
        undefined,
        "FAST"
      );

      doc.addImage(
        heatmapData,
        "PNG",
        margin + 94,
        imageY + 4,
        imageWidth,
        imageHeight,
        undefined,
        "FAST"
      );

      // Model details
      const modelsY = imageY + imageHeight + 17;

      if (modelsY > 260) {
        doc.addPage();
      }

      const finalY = modelsY > 260 ? 25 : modelsY;

      doc.setFont("helvetica", "bold");
      doc.setFontSize(12);
      doc.setTextColor(30, 42, 60);
      doc.text("Ensemble Models", margin, finalY);

      doc.setFont("helvetica", "normal");
      doc.setFontSize(9);
      doc.setTextColor(65, 78, 96);

      models.forEach((model, index) => {
        const column = index < 3 ? 0 : 1;
        const row = index < 3 ? index : index - 3;

        doc.text(
          `${index + 1}. ${model}`,
          margin + column * 92,
          finalY + 8 + row * 7
        );
      });

      doc.setFontSize(8);
      doc.setTextColor(125, 135, 148);
      doc.text(
        "Generated by VisionAI Industrial Defect Inspection. Anomaly score is not a probability.",
        margin,
        286
      );

      const safeName = file.name
        .replace(/\.[^/.]+$/, "")
        .replace(/[^a-z0-9_-]/gi, "_");

      doc.save(`VisionAI_Report_${safeName}.pdf`);

    } catch (reportError) {
      setError(
        reportError.message || "Unable to generate the PDF report."
      );
    }
  };

  const resetInspection = () => {
    if (preview) URL.revokeObjectURL(preview);

    setFile(null);
    setPreview("");
    setResult(null);
    setError("");
  };

  const clearHistory = () => {
    if (window.confirm("Are you sure you want to delete all inspection history?")) {
      setHistory([]);
    }
  };

  const navItems = [
    { label: "Dashboard", icon: LayoutDashboard, id: "dashboard-section" },
    { label: "Inspection", icon: ScanSearch, id: "inspection-section" },
    { label: "History", icon: History, id: "history-section" },
    { label: "Analytics", icon: Activity, id: "analytics-section" }
  ];

  return (
    <div className="app-shell">

      {/* SIDEBAR */}
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">
            <ScanSearch size={25} />
          </div>

          <div>
            <h2>VISION<span>AI</span></h2>
            <small>INDUSTRIAL INTELLIGENCE</small>
          </div>
        </div>

        <div className="nav-label">WORKSPACE</div>

        <nav>
          {navItems.map(item => {
            const Icon = item.icon;

            return (
              <button
                key={item.id}
                className="nav-item"
                onClick={() => navigateTo(item.id)}
              >
                <Icon size={19} />
                {item.label}
              </button>
            );
          })}
        </nav>

        <div className="sidebar-bottom">
          <div className="system-card">
            <div className="system-heading">
              <span className="live-dot" /> SYSTEM STATUS
            </div>

            <h3>AI Engine Online</h3>
            <p>Five-model ensemble ready</p>
            <div className="system-line"><span /></div>
            <small>API CONNECTION · LOCAL</small>
          </div>

          <button
            className="nav-item"
            onClick={() => navigateTo("analytics-section")}
          >
            <Settings size={19} /> Settings & Analytics
          </button>

          <div className="profile">
            <div className="avatar">AI</div>
            <div>
              <strong>Inspection System</strong>
              <small>Administrator</small>
            </div>
          </div>
        </div>
      </aside>

      {/* MAIN CONTENT */}
      <main className="main-content" id="dashboard-section">

        <header className="topbar">
          <div>
            <div className="breadcrumb">
              WORKSPACE <ChevronRight size={13} /> OVERVIEW
            </div>
            <h1>Inspection Dashboard</h1>
          </div>

          <div className="top-actions">
            <div className="date-label">
              <Clock3 size={16} /> AI INSPECTION CENTER
            </div>

            <button
              className="icon-button"
              onClick={() => navigateTo("history-section")}
              title="View inspection history"
            >
              <Bell size={19} />
            </button>
          </div>
        </header>

        {/* WELCOME */}
        <section className="welcome">
          <div>
            <div className="eyebrow">
              <span className="live-dot" /> INTELLIGENT QUALITY CONTROL
            </div>

            <h2>
              Precision inspection.<br />
              <span>Powered by AI.</span>
            </h2>

            <p>
              Analyze industrial components using five complementary
              deep learning models in one unified inspection pipeline.
            </p>
          </div>

          <div className="welcome-art">
            <div className="orbit orbit-one" />
            <div className="orbit orbit-two" />
            <div className="scanner">
              <ScanSearch size={72} />
            </div>
            <div className="art-tag">
              <Zap size={14} /> ENSEMBLE ACTIVE
            </div>
          </div>
        </section>

        {/* SUMMARY CARDS */}
        <section className="stats-grid">
          <div className="stat-card">
            <div className="stat-top">
              <span>AI MODELS</span><Cpu size={19} />
            </div>
            <h2>05</h2>
            <p>Models integrated</p>
          </div>

          <div className="stat-card">
            <div className="stat-top">
              <span>PRODUCT CATEGORIES</span><Layers size={19} />
            </div>
            <h2>03</h2>
            <p>Cable · Capsule · Hazelnut</p>
          </div>

          <div className="stat-card">
            <div className="stat-top">
              <span>TOTAL INSPECTIONS</span><Activity size={19} />
            </div>
            <h2>{String(totalInspections).padStart(2, "0")}</h2>
            <p>Saved inspection records</p>
          </div>

          <div className="stat-card">
            <div className="stat-top">
              <span>ENGINE STATUS</span><ShieldCheck size={19} />
            </div>
            <h2 className="online-text">ONLINE</h2>
            <p>Ready for inspection</p>
          </div>
        </section>

        {/* INSPECTION WORKSPACE */}
        <section className="workspace-grid" id="inspection-section">

          <div className="panel inspection-panel">
            <div className="panel-heading">
              <div>
                <span className="section-kicker">01 / INPUT</span>
                <h3>New Inspection</h3>
              </div>
              <span className="step-badge">IMAGE ANALYSIS</span>
            </div>

            <label className="field-label">PRODUCT CATEGORY</label>

            <div className="category-options">
              {["cable", "capsule", "hazelnut"].map(item => (
                <button
                  key={item}
                  onClick={() => {
                    setCategory(item);
                    setResult(null);
                  }}
                  className={`category-button ${category === item ? "selected" : ""}`}
                >
                  {item.charAt(0).toUpperCase() + item.slice(1)}
                  {category === item && <CheckCircle2 size={16} />}
                </button>
              ))}
            </div>

            <label className="field-label">UPLOAD INSPECTION IMAGE</label>

            <div
              className={`upload-zone ${dragging ? "dragging" : ""} ${preview ? "has-image" : ""}`}
              onDragOver={e => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={e => {
                e.preventDefault();
                setDragging(false);
                selectFile(e.dataTransfer.files[0]);
              }}
            >
              {preview ? (
                <>
                  <img src={preview} alt="Selected inspection" />

                  <button
                    className="remove-image"
                    onClick={resetInspection}
                    title="Remove image"
                  >
                    <X size={16} />
                  </button>

                  <div className="image-caption">
                    <Image size={15} /> {file?.name}
                  </div>
                </>
              ) : (
                <>
                  <div className="upload-icon">
                    <UploadCloud size={29} />
                  </div>

                  <h4>Drop your image here</h4>
                  <p>or browse files from your device</p>

                  <label className="browse-button">
                    Browse Image
                    <input
                      type="file"
                      accept="image/*"
                      hidden
                      onChange={e => selectFile(e.target.files[0])}
                    />
                  </label>

                  <small>SUPPORTED: JPG · JPEG · PNG</small>
                </>
              )}
            </div>

            {error && (
              <div className="error-message">
                <AlertTriangle size={17} /> {error}
              </div>
            )}

            <button
              className="inspect-button"
              onClick={inspectImage}
              disabled={loading || !file}
            >
              {loading ? (
                <>
                  <LoaderCircle className="spin" size={19} />
                  Analyzing Image...
                </>
              ) : (
                <>
                  <ScanSearch size={19} />
                  Run AI Inspection
                  <ArrowUpRight size={18} />
                </>
              )}
            </button>

            <p className="secure-note">
              <ShieldCheck size={14} />
              Automated analysis using all five AI models
            </p>
          </div>

          {/* RESULTS */}
          <div className="panel result-panel">
            <div className="panel-heading">
              <div>
                <span className="section-kicker">02 / OUTPUT</span>
                <h3>Inspection Results</h3>
              </div>

              <span className="result-indicator">
                <span className="live-dot" /> LIVE RESULTS
              </span>
            </div>

            {!result ? (
              <div className="empty-result">
                <div className="empty-graphic">
                  <ScanSearch size={54} />
                </div>

                <h3>
                  {loading ? "Analyzing your image..." : "Awaiting inspection"}
                </h3>

                <p>
                  {loading
                    ? "The five-model ensemble is processing your image."
                    : "Upload an industrial image and run the AI inspection to see your results here."}
                </p>

                {loading && <div className="loading-track"><span /></div>}
              </div>
            ) : (
              <div className="result-content">
                <div className={`decision-banner ${result.decision === "OK" ? "decision-ok" : "decision-defect"}`}>
                  {result.decision === "OK"
                    ? <CheckCircle2 size={32} />
                    : <AlertTriangle size={32} />}

                  <div>
                    <small>FINAL INSPECTION DECISION</small>
                    <h2>
                      {result.decision === "OK"
                        ? "PRODUCT APPROVED"
                        : "DEFECT DETECTED"}
                    </h2>
                  </div>
                </div>

                <div className="result-metrics">
                  <div>
                    <small>ANOMALY SCORE</small>
                    <strong>{(result.anomaly_score * 100).toFixed(2)}%</strong>
                  </div>

                  <div>
                    <small>DECISION THRESHOLD</small>
                    <strong>{(result.threshold * 100).toFixed(2)}%</strong>
                  </div>
                </div>

                <div className="heatmap-heading">
                  <h4>AI ANOMALY HEATMAP</h4>
                  <span>256 × 256 PX</span>
                </div>

                <img
                  className="heatmap-image"
                  src={`data:image/png;base64,${result.heatmap}`}
                  alt="AI anomaly heatmap"
                />

                <div className="heatmap-legend">
                  <span>LOW ANOMALY</span>
                  <div />
                  <span>HIGH ANOMALY</span>
                </div>

                <div className="model-count">
                  <Cpu size={17} />
                  {result.models_used} AI MODELS USED IN ENSEMBLE
                </div>

                {/* PDF DOWNLOAD BUTTON */}
                <button
                  className="inspect-button report-download-button"
                  onClick={downloadReport}
                  type="button"
                >
                  <Download size={18} />
                  Download PDF Inspection Report
                </button>
              </div>
            )}
          </div>
        </section>

        {/* MODEL ARCHITECTURE */}
        <section className="panel model-panel">
          <div className="panel-heading">
            <div>
              <span className="section-kicker">03 / INTELLIGENCE</span>
              <h3>AI Model Architecture</h3>
            </div>
            <span className="step-badge">5-MODEL ENSEMBLE</span>
          </div>

          <div className="model-grid">
            {models.map((model, index) => (
              <div className="model-card" key={model}>
                <div className="model-number">0{index + 1}</div>
                <div>
                  <h4>{model}</h4>
                  <p>Integrated model</p>
                </div>
                <CheckCircle2 className="model-check" size={18} />
              </div>
            ))}
          </div>
        </section>

        {/* INSPECTION HISTORY */}
        <section className="panel history-panel" id="history-section">
          <div className="panel-heading">
            <div>
              <span className="section-kicker">04 / ACTIVITY</span>
              <h3>Inspection History</h3>
            </div>

            <div className="top-actions">
              <span className="step-badge">{history.length} RECORDS</span>

              {history.length > 0 && (
                <button
                  className="icon-button"
                  onClick={clearHistory}
                  title="Clear all history"
                >
                  <Trash2 size={17} />
                </button>
              )}
            </div>
          </div>

          <div className="history-filters">
            <div className="history-search">
              <Search size={17} />
              <input
                type="text"
                placeholder="Search filename or category..."
                value={searchTerm}
                onChange={e => setSearchTerm(e.target.value)}
              />
            </div>

            <div className="history-select">
              <Filter size={16} />
              <select
                value={filterCategory}
                onChange={e => setFilterCategory(e.target.value)}
              >
                <option value="all">All Categories</option>
                <option value="cable">Cable</option>
                <option value="capsule">Capsule</option>
                <option value="hazelnut">Hazelnut</option>
              </select>
            </div>

            <select
              value={filterDecision}
              onChange={e => setFilterDecision(e.target.value)}
            >
              <option value="all">All Results</option>
              <option value="OK">Approved</option>
              <option value="DEFECT">Defective</option>
            </select>
          </div>

          {filteredHistory.length === 0 ? (
            <p className="history-empty">
              {history.length === 0
                ? "Your completed inspections will appear here."
                : "No inspections match your search or filters."}
            </p>
          ) : (
            <div className="history-list">
              {filteredHistory.map(item => (
                <div className="history-row" key={item.id}>
                  <div className="history-file">
                    <Image size={18} />
                  </div>

                  <div className="history-details">
                    <strong>{item.filename}</strong>
                    <small>
                      {item.category} · {new Date(item.time).toLocaleString()}
                    </small>
                  </div>

                  <span className={`history-status ${item.decision === "OK" ? "ok" : "defect"}`}>
                    {item.decision}
                  </span>

                  <strong className="history-score">
                    {(item.score * 100).toFixed(1)}%
                  </strong>
                </div>
              ))}
            </div>
          )}
        </section>

        {/* ANALYTICS */}
        <section className="panel history-panel" id="analytics-section">
          <div className="panel-heading">
            <div>
              <span className="section-kicker">05 / PERFORMANCE</span>
              <h3>Inspection Analytics</h3>
            </div>
            <span className="step-badge">LIVE DATA</span>
          </div>

          <div className="stats-grid">
            <div className="stat-card">
              <div className="stat-top">
                <span>TOTAL INSPECTIONS</span>
                <Activity size={18} />
              </div>
              <h2>{totalInspections}</h2>
              <p>Saved records</p>
            </div>

            <div className="stat-card">
              <div className="stat-top">
                <span>APPROVED PRODUCTS</span>
                <CheckCircle2 size={18} />
              </div>
              <h2 className="online-text">{approvedCount}</h2>
              <p>Passed inspection</p>
            </div>

            <div className="stat-card">
              <div className="stat-top">
                <span>DEFECT DETECTED</span>
                <AlertTriangle size={18} />
              </div>
              <h2>{defectCount}</h2>
              <p>Failed inspection</p>
            </div>

            <div className="stat-card">
              <div className="stat-top">
                <span>DEFECT RATE</span>
                <Activity size={18} />
              </div>
              <h2>{defectRate}%</h2>
              <p>Of all inspections</p>
            </div>
          </div>

          <h4 className="field-label">CATEGORY DISTRIBUTION</h4>

          <div className="history-list">
            {["cable", "capsule", "hazelnut"].map(item => {
              const count = history.filter(
                record => record.category === item
              ).length;

              const percentage = totalInspections
                ? (count / totalInspections) * 100
                : 0;

              return (
                <div className="history-row" key={item}>
                  <div className="history-details">
                    <strong>{item.toUpperCase()}</strong>
                    <small>{count} inspections</small>
                    <div className="loading-track">
                      <span style={{ width: `${percentage}%` }} />
                    </div>
                  </div>

                  <strong className="history-score">
                    {percentage.toFixed(1)}%
                  </strong>
                </div>
              );
            })}
          </div>
        </section>

        <footer>
          <span>VISION AI · INDUSTRIAL DEFECT INSPECTION</span>
          <span>POWERED BY DEEP LEARNING & COMPUTER VISION</span>
        </footer>

      </main>
    </div>
  );
}

export default App;
