import { useState, useEffect } from "react";
import jsPDF from "jspdf";
import {
  Activity, ShieldCheck, LayoutDashboard, ScanSearch,
  History, Settings, Bell, Search, UploadCloud, Image,
  CheckCircle2, AlertTriangle, AlertCircle, Cpu, Layers, Zap,
  ArrowUpRight, Clock3, ChevronRight, X, LoaderCircle,
  Trash2, Filter, Download
} from "lucide-react";
import "./App.css";

const API_URL = "http://127.0.0.1:8000";

const models = [
  {
    name: "ResNet18 Classification",
    value: "classification",
    role: "GOOD / DEFECTIVE classification & confidence"
  },
  {
    name: "SegFormer-B2 Segmentation",
    value: "segmentation",
    role: "Pixel-level defect localization & area %"
  },
  {
    name: "PatchCore ResNet18",
    value: "patchcore",
    role: "Raw feature-distance anomaly detection"
  }
];

const statusTone = status => {
  if (status === "GOOD") return "ok";
  if (status === "DEFECTIVE") return "defect";
  return "review";
};

const statusLabel = status => {
  if (status === "GOOD") return "GOOD";
  if (status === "DEFECTIVE") return "DEFECTIVE";
  return "REVIEW REQUIRED";
};

const riskTone = risk => {
  if (risk >= 0.65) return "defect";
  if (risk >= 0.35) return "review";
  return "ok";
};

const formatHistoryStatus = item => {
  if (item.final_status) return item.final_status;
  if (item.prediction) return item.prediction.toUpperCase();
  return item.modelName || "LEGACY";
};

const formatHistoryTone = item => {
  if (item.final_status) return statusTone(item.final_status);
  if (item.prediction === "good") return "ok";
  if (item.prediction === "defective") return "defect";
  return "review";
};

const formatHistoryScore = item => {
  if (typeof item.final_score === "number") {
    return `${item.final_score.toFixed(1)}%`;
  }
  if (item.model === "classification" && typeof item.confidence === "number") {
    return `${item.confidence.toFixed(1)}%`;
  }
  if (
    item.model === "segmentation" &&
    typeof item.defect_pixel_percentage === "number"
  ) {
    return `${item.defect_pixel_percentage.toFixed(1)}%`;
  }
  if (typeof item.anomaly_score === "number") {
    return item.anomaly_score.toFixed(4);
  }
  return "—";
};

function App() {
  const [category, setCategory] = useState("cable");

  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [dragging, setDragging] = useState(false);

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

  useEffect(() => {
    localStorage.setItem("visionAI_history", JSON.stringify(history));
  }, [history]);

  const totalInspections = history.length;

  const combinedHistory = history.filter(item => item.final_status);

  const approvedCount = combinedHistory.filter(
    item => item.final_status === "GOOD"
  ).length;

  const defectCount = combinedHistory.filter(
    item => item.final_status === "DEFECTIVE"
  ).length;

  const reviewCount = combinedHistory.filter(
    item => item.final_status === "REVIEW REQUIRED"
  ).length;

  const defectRate = combinedHistory.length
    ? ((defectCount / combinedHistory.length) * 100).toFixed(1)
    : "0.0";

  const filteredHistory = history.filter(item => {
    const matchesSearch =
      (item.filename || "").toLowerCase().includes(searchTerm.toLowerCase()) ||
      (item.category || "").toLowerCase().includes(searchTerm.toLowerCase());

    const matchesCategory =
      filterCategory === "all" || item.category === filterCategory;

    const itemStatus = formatHistoryStatus(item);
    const matchesDecision =
      filterDecision === "all" ||
      (filterDecision === "GOOD" && itemStatus === "GOOD") ||
      (filterDecision === "DEFECTIVE" && itemStatus === "DEFECTIVE") ||
      (filterDecision === "REVIEW REQUIRED" && itemStatus === "REVIEW REQUIRED");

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

  // --------------------------------------------------
  // COMBINED THREE-MODEL API REQUEST
  // --------------------------------------------------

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
      formData.append("category", category);
      formData.append("file", file);

      const response = await fetch(`${API_URL}/predict/combined`, {
        method: "POST",
        body: formData
      });

      if (!response.ok) {
        let message = "Combined inspection failed.";
        try {
          const details = await response.json();
          if (details.detail) message = details.detail;
        } catch {
          // keep fallback message
        }
        throw new Error(message);
      }

      const data = await response.json();
      setResult(data);

      const record = {
        id: Date.now(),
        model: "combined",
        modelName: "Combined 3-Model Inspection",
        category: data.category,
        final_status: data.final_status,
        final_score: data.final_score,
        defect_risk_index: data.defect_risk_index,
        resnet_confidence: data.models?.resnet18?.confidence ?? null,
        segformer_defect_pct:
          data.models?.segformer_b2?.defect_pixel_percentage ?? null,
        patchcore_anomaly_score:
          data.models?.patchcore_resnet18?.anomaly_score ?? null,
        filename: file.name,
        time: new Date().toISOString()
      };

      setHistory(previous => [record, ...previous]);
    } catch (err) {
      setError(
        err.message.includes("Failed to fetch")
          ? "Cannot connect to the AI server. Make sure FastAPI is running on port 8000."
          : err.message
      );
    } finally {
      setLoading(false);
    }
  };

  // --------------------------------------------------
  // PDF REPORT (COMBINED INSPECTION)
  // --------------------------------------------------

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
      doc.text(
        "COMBINED THREE-MODEL INDUSTRIAL INSPECTION REPORT",
        margin,
        25
      );
      doc.text(`Generated: ${new Date().toLocaleString()}`, margin, 32);

      // Summary
      doc.setTextColor(30, 42, 60);
      doc.setFont("helvetica", "bold");
      doc.setFontSize(14);
      doc.text("Combined Inspection Summary", margin, 51);

      const rn = result.models.resnet18;
      const sg = result.models.segformer_b2;
      const pc = result.models.patchcore_resnet18;

      const details = [
        ["Final Status", result.final_status],
        ["Final Inspection Score", `${result.final_score.toFixed(2)}% (not a guaranteed probability)`],
        ["Product Category", result.category.toUpperCase()],
        ["Image Filename", file.name],
        ["ResNet18 Classification", `${rn.prediction.toUpperCase()} (${rn.confidence.toFixed(2)}% confidence, weight ${(rn.weight * 100).toFixed(0)}%)`],
        ["SegFormer-B2 Defect Pixels", `${sg.defect_pixel_percentage.toFixed(2)}% (verdict: ${sg.verdict}, weight ${(sg.weight * 100).toFixed(0)}%)`],
        ["PatchCore Anomaly Score", `${pc.anomaly_score.toFixed(6)} (raw distance, not probability; weight ${(pc.weight * 100).toFixed(0)}%)`]
      ];

      let y = 63;
      doc.setFontSize(10);

      details.forEach(([label, value]) => {
        doc.setFont("helvetica", "bold");
        doc.text(`${label}:`, margin, y);

        doc.setFont("helvetica", "normal");
        const lines = doc.splitTextToSize(String(value), 112);
        doc.text(lines, margin + 58, y);

        y += Math.max(8, lines.length * 5);
      });

      // Explanation
      doc.setFont("helvetica", "bold");
      doc.setFontSize(12);
      doc.text("Decision Explanation", margin, y + 6);

      doc.setFont("helvetica", "normal");
      doc.setFontSize(9);
      const expLines = doc.splitTextToSize(
        result.explanation,
        pageWidth - margin * 2
      );
      doc.text(expLines, margin, y + 14);
      y += 18 + expLines.length * 4.5;

      // Inspection image
      if (y + 80 > 270) {
        doc.addPage();
        y = 20;
      }

      doc.setFont("helvetica", "bold");
      doc.setFontSize(12);
      doc.text("Inspection Image", margin, y + 4);

      doc.addImage(
        originalImageData,
        "JPEG",
        margin,
        y + 10,
        85,
        68,
        undefined,
        "FAST"
      );

      doc.setFontSize(8);
      doc.setTextColor(125, 135, 148);
      doc.text(
        "Generated by VisionAI Combined Inspection (ResNet18 + SegFormer-B2 + PatchCore ResNet18).",
        margin,
        286
      );

      const safeName = file.name
        .replace(/\.[^/.]+$/, "")
        .replace(/[^a-z0-9_-]/gi, "_");

      doc.save(`VisionAI_Combined_Report_${safeName}.pdf`);
    } catch (reportError) {
      setError(
        reportError.message || "Unable to generate the PDF report."
      );
    }
  };

  // --------------------------------------------------
  // RESET AND HISTORY
  // --------------------------------------------------

  const resetInspection = () => {
    if (preview) URL.revokeObjectURL(preview);

    setFile(null);
    setPreview("");
    setResult(null);
    setError("");
  };

  const clearHistory = () => {
    if (
      window.confirm(
        "Are you sure you want to delete all inspection history?"
      )
    ) {
      setHistory([]);
    }
  };

  const navItems = [
    {
      label: "Dashboard",
      icon: LayoutDashboard,
      id: "dashboard-section"
    },
    {
      label: "Inspection",
      icon: ScanSearch,
      id: "inspection-section"
    },
    {
      label: "History",
      icon: History,
      id: "history-section"
    },
    {
      label: "Analytics",
      icon: Activity,
      id: "analytics-section"
    }
  ];

  // --------------------------------------------------
  // ONE COMBINED RESULT DISPLAY
  // --------------------------------------------------

  const renderCombinedResult = () => {
    if (!result) return null;

    const tone = statusTone(result.final_status);
    const rn = result.models.resnet18;
    const sg = result.models.segformer_b2;
    const pc = result.models.patchcore_resnet18;

    const StatusIcon =
      result.final_status === "GOOD"
        ? CheckCircle2
        : result.final_status === "DEFECTIVE"
          ? AlertTriangle
          : AlertCircle;

    return (
      <>
        {/* ONE MAIN FINAL DECISION BANNER */}
        <div
          className={`decision-banner decision-${tone}`}
          data-testid="combined-status-banner"
        >
          <StatusIcon size={34} />
          <div>
            <small>COMBINED AI INSPECTION DECISION</small>
            <h2>{statusLabel(result.final_status)}</h2>
          </div>
          <div className="decision-banner-meta">
            <span className="category-pill">
              {result.category.toUpperCase()}
            </span>
          </div>
        </div>

        {/* ONE PROMINENT FINAL INSPECTION SCORE */}
        <div className="score-hero" data-testid="combined-final-score">
          <div className="score-hero-top">
            <div>
              <small>FINAL INSPECTION SCORE</small>
              <div className={`score-hero-value ${tone}`}>
                {result.final_score.toFixed(2)}%
              </div>
            </div>
            <span className="step-badge">
              RISK INDEX: {result.defect_risk_index.toFixed(2)}
            </span>
          </div>

          <div className="score-meter">
            <div
              className={`score-meter-fill ${tone}`}
              style={{
                width: `${Math.max(0, Math.min(100, result.final_score))}%`
              }}
            />
          </div>

          <div className="score-meter-scale">
            <span>0% DEFECTIVE</span>
            <span>35%–65% REVIEW BAND</span>
            <span>100% GOOD</span>
          </div>

          <p className="score-disclaimer">
            Composite score from calibrated ResNet18, SegFormer-B2, and PatchCore
            evidence — not a guaranteed probability of product quality.
          </p>
        </div>

        {/* DECISION EXPLANATION */}
        <div className="explanation-box">
          <small>DECISION EXPLANATION</small>
          <p>{result.explanation}</p>
        </div>

        {/* MODEL EVIDENCE INSIDE THE SAME COMBINED REPORT */}
        <h4 className="field-label">
          MODEL EVIDENCE (COMBINED INTO SCORE ABOVE)
        </h4>

        <div className="evidence-list">
          {/* 1. ResNet18 */}
          <div className="evidence-item">
            <div className="evidence-item-head">
              <div className="evidence-title">
                <span>1. ResNet18 Classification</span>
                <span className="evidence-weight">
                  Weight {(rn.weight * 100).toFixed(0)}%
                </span>
              </div>
              <span
                className={`evidence-badge ${
                  rn.verdict === "GOOD" ? "ok" : "defect"
                }`}
              >
                {rn.verdict}
              </span>
            </div>
            <div className="evidence-item-metrics">
              <span>
                Prediction: <strong>{rn.prediction.toUpperCase()}</strong>
              </span>
              <span>
                Confidence: <strong>{rn.confidence.toFixed(2)}%</strong>
              </span>
            </div>
            <div className="evidence-risk-track">
              <div
                className={`evidence-risk-fill ${riskTone(rn.normalized_risk)}`}
                style={{ width: `${rn.normalized_risk * 100}%` }}
              />
            </div>
            <div className="evidence-subnote">
              Defective probability: {rn.defective_probability.toFixed(1)}% ·
              Normalized defect risk: {(rn.normalized_risk * 100).toFixed(0)}%
            </div>
          </div>

          {/* 2. SegFormer-B2 */}
          <div className="evidence-item">
            <div className="evidence-item-head">
              <div className="evidence-title">
                <span>2. SegFormer-B2 Segmentation</span>
                <span className="evidence-weight">
                  Weight {(sg.weight * 100).toFixed(0)}%
                  {!sg.is_primary_consensus ? " · Auxiliary" : ""}
                </span>
              </div>
              <span
                className={`evidence-badge ${
                  sg.verdict === "GOOD" ? "ok" : "defect"
                }`}
              >
                {sg.verdict}
              </span>
            </div>
            <div className="evidence-item-metrics">
              <span>
                Defect Pixel Area:{" "}
                <strong>{sg.defect_pixel_percentage.toFixed(2)}%</strong>
              </span>
              <span>
                Threshold:{" "}
                <strong>{sg.decision_threshold_pct.toFixed(2)}%</strong>
              </span>
            </div>
            <div className="evidence-risk-track">
              <div
                className={`evidence-risk-fill ${riskTone(sg.normalized_risk)}`}
                style={{ width: `${sg.normalized_risk * 100}%` }}
              />
            </div>
            <div className="evidence-subnote">
              Normalized defect risk: {(sg.normalized_risk * 100).toFixed(0)}% ·
              Mask threshold: {sg.segmentation_threshold}
            </div>
          </div>

          {/* 3. PatchCore ResNet18 */}
          <div className="evidence-item">
            <div className="evidence-item-head">
              <div className="evidence-title">
                <span>3. PatchCore ResNet18 Anomaly</span>
                <span className="evidence-weight">
                  Weight {(pc.weight * 100).toFixed(0)}%
                </span>
              </div>
              <span
                className={`evidence-badge ${
                  pc.verdict === "GOOD" ? "ok" : "defect"
                }`}
              >
                {pc.verdict}
              </span>
            </div>
            <div className="evidence-item-metrics">
              <span>
                Anomaly Score:{" "}
                <strong>{pc.anomaly_score.toFixed(4)}</strong>
              </span>
              <span>
                Threshold: <strong>{pc.threshold.toFixed(4)}</strong>
              </span>
            </div>
            <div className="evidence-risk-track">
              <div
                className={`evidence-risk-fill ${riskTone(pc.normalized_risk)}`}
                style={{ width: `${pc.normalized_risk * 100}%` }}
              />
            </div>
            <div className="evidence-subnote">
              Raw Euclidean feature distance (not a probability) · Normalized
              anomaly risk: {(pc.normalized_risk * 100).toFixed(0)}%
            </div>
          </div>
        </div>

        {/* VISUAL EVIDENCE INSIDE THE SAME REPORT */}
        {(sg.binary_mask || pc.anomaly_map) && (
          <div className="visual-evidence-grid">
            {sg.binary_mask && (
              <div className="visual-evidence-card">
                <small>SEGFORMER DEFECT MASK</small>
                <canvas
                  className="heatmap-image"
                  ref={canvas => {
                    if (!canvas || !sg.binary_mask) return;
                    const rows = sg.binary_mask;
                    const height = rows.length;
                    const width = rows[0]?.length || 0;
                    if (!width || !height) return;

                    canvas.width = width;
                    canvas.height = height;
                    const context = canvas.getContext("2d");
                    const imageData = context.createImageData(width, height);

                    for (let y = 0; y < height; y++) {
                      for (let x = 0; x < width; x++) {
                        const index = (y * width + x) * 4;
                        const defective = rows[y][x] > 0;
                        imageData.data[index] = defective ? 255 : 20;
                        imageData.data[index + 1] = defective ? 55 : 30;
                        imageData.data[index + 2] = defective ? 45 : 45;
                        imageData.data[index + 3] = 255;
                      }
                    }

                    context.putImageData(imageData, 0, 0);
                  }}
                />
              </div>
            )}

            {pc.anomaly_map && (
              <div className="visual-evidence-card">
                <small>PATCHCORE ANOMALY MAP</small>
                <canvas
                  className="heatmap-image"
                  ref={canvas => {
                    if (!canvas || !pc.anomaly_map) return;
                    const rows = pc.anomaly_map;
                    const height = rows.length;
                    const width = rows[0]?.length || 0;
                    if (!width || !height) return;

                    canvas.width = width;
                    canvas.height = height;

                    let min = Infinity;
                    let max = -Infinity;
                    for (let y = 0; y < height; y++) {
                      for (let x = 0; x < width; x++) {
                        const v = rows[y][x];
                        if (v < min) min = v;
                        if (v > max) max = v;
                      }
                    }
                    const range = max - min || 1;

                    const context = canvas.getContext("2d");
                    const imageData = context.createImageData(width, height);

                    for (let y = 0; y < height; y++) {
                      for (let x = 0; x < width; x++) {
                        const norm = (rows[y][x] - min) / range;
                        const index = (y * width + x) * 4;
                        imageData.data[index] = Math.round(255 * norm);
                        imageData.data[index + 1] = Math.round(100 * (1 - norm));
                        imageData.data[index + 2] = 30;
                        imageData.data[index + 3] = 255;
                      }
                    }

                    context.putImageData(imageData, 0, 0);
                  }}
                />
                <div className="heatmap-legend">
                  <span>LOW</span>
                  <div />
                  <span>HIGH</span>
                </div>
              </div>
            )}
          </div>
        )}
      </>
    );
  };

  return (
    <div className="app-shell">
      {/* SIDEBAR */}
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">
            <ScanSearch size={25} />
          </div>

          <div>
            <h2>
              VISION<span>AI</span>
            </h2>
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

            <h3>Combined Engine Ready</h3>
            <p>3 AI models · 1 unified verdict</p>
            <div className="system-line">
              <span />
            </div>
            <small>ENDPOINT · /PREDICT/COMBINED</small>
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
              <Clock3 size={16} /> COMBINED AI INSPECTION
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
              Precision inspection.
              <br />
              <span>One unified verdict.</span>
            </h2>

            <p>
              Upload a single industrial image to run ResNet18, SegFormer-B2,
              and PatchCore ResNet18 together and receive one combined decision
              with one calibrated inspection score.
            </p>
          </div>

          <div className="welcome-art">
            <div className="orbit orbit-one" />
            <div className="orbit orbit-two" />
            <div className="scanner">
              <ScanSearch size={72} />
            </div>
            <div className="art-tag">
              <Zap size={14} /> 3-MODEL FUSION ACTIVE
            </div>
          </div>
        </section>

        {/* SUMMARY CARDS */}
        <section className="stats-grid">
          <div className="stat-card">
            <div className="stat-top">
              <span>AI MODELS</span>
              <Cpu size={19} />
            </div>
            <h2>03</h2>
            <p>Analyzed together per upload</p>
          </div>

          <div className="stat-card">
            <div className="stat-top">
              <span>PRODUCT CATEGORIES</span>
              <Layers size={19} />
            </div>
            <h2>03</h2>
            <p>Cable · Capsule · Hazelnut</p>
          </div>

          <div className="stat-card">
            <div className="stat-top">
              <span>TOTAL INSPECTIONS</span>
              <Activity size={19} />
            </div>
            <h2>{String(totalInspections).padStart(2, "0")}</h2>
            <p>Saved inspection records</p>
          </div>

          <div className="stat-card">
            <div className="stat-top">
              <span>ENGINE STATUS</span>
              <ShieldCheck size={19} />
            </div>
            <h2 className="online-text">ONLINE</h2>
            <p>Combined decision engine ready</p>
          </div>
        </section>

        {/* INSPECTION WORKSPACE */}
        <section className="workspace-grid" id="inspection-section">
          <div className="panel inspection-panel">
            <div className="panel-heading">
              <div>
                <span className="section-kicker">01 / INPUT</span>
                <h3>New Combined Inspection</h3>
              </div>
              <span className="step-badge">1 UPLOAD → 3 MODELS</span>
            </div>

            <label className="field-label">ACTIVE AI PIPELINE</label>
            <div className="combined-pipeline-strip">
              <div className="pipeline-chip">
                <Cpu size={14} /> ResNet18
              </div>
              <div className="pipeline-chip">
                <Layers size={14} /> SegFormer-B2
              </div>
              <div className="pipeline-chip">
                <Activity size={14} /> PatchCore
              </div>
            </div>

            <label className="field-label">PRODUCT CATEGORY</label>

            <div className="category-options">
              {["cable", "capsule", "hazelnut"].map(item => (
                <button
                  key={item}
                  onClick={() => {
                    setCategory(item);
                    setResult(null);
                    setError("");
                  }}
                  className={`category-button ${
                    category === item ? "selected" : ""
                  }`}
                >
                  {item.charAt(0).toUpperCase() + item.slice(1)}
                  {category === item && <CheckCircle2 size={16} />}
                </button>
              ))}
            </div>

            <label className="field-label">UPLOAD INSPECTION IMAGE</label>

            <div
              className={`upload-zone ${dragging ? "dragging" : ""} ${
                preview ? "has-image" : ""
              }`}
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
                      accept="image/jpeg,image/png,image/bmp"
                      hidden
                      onChange={e => selectFile(e.target.files[0])}
                    />
                  </label>

                  <small>SUPPORTED: JPG · JPEG · PNG · BMP</small>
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
                  Running 3 AI Models...
                </>
              ) : (
                <>
                  <ScanSearch size={19} />
                  Run Combined Inspection
                  <ArrowUpRight size={18} />
                </>
              )}
            </button>

            <p className="secure-note">
              <ShieldCheck size={14} />
              All three models analyze the uploaded image together and return
              one unified report.
            </p>
          </div>

          {/* ONE COMBINED RESULT PANEL */}
          <div className="panel result-panel">
            <div className="panel-heading">
              <div>
                <span className="section-kicker">02 / COMBINED OUTPUT</span>
                <h3>Inspection Report</h3>
              </div>

              <span className="result-indicator">
                <span className="live-dot" />{" "}
                {loading ? "ANALYZING" : "UNIFIED RESULT"}
              </span>
            </div>

            {!result ? (
              <div className="empty-result">
                <div className="empty-graphic">
                  {loading ? (
                    <LoaderCircle className="spin" size={48} />
                  ) : (
                    <ScanSearch size={54} />
                  )}
                </div>

                <h3>
                  {loading
                    ? "Analyzing with all 3 AI models..."
                    : "Awaiting inspection"}
                </h3>

                <p>
                  {loading
                    ? "Running ResNet18 classification, SegFormer-B2 segmentation, and PatchCore ResNet18 anomaly detection..."
                    : "Upload an industrial image, choose its category, and run the combined inspection."}
                </p>

                {loading && (
                  <div className="loading-track">
                    <span />
                  </div>
                )}
              </div>
            ) : (
              <div className="result-content">
                {renderCombinedResult()}

                <button
                  className="inspect-button report-download-button"
                  onClick={downloadReport}
                  type="button"
                >
                  <Download size={18} />
                  Download Combined PDF Report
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
            <span className="step-badge">3 MODELS → 1 DECISION</span>
          </div>

          <div className="model-grid">
            {models.map((model, index) => (
              <div className="model-card" key={model.value}>
                <div className="model-number">0{index + 1}</div>
                <div>
                  <h4>{model.name}</h4>
                  <p>{model.role}</p>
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
              <option value="GOOD">Good</option>
              <option value="DEFECTIVE">Defective</option>
              <option value="REVIEW REQUIRED">Review Required</option>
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
                      {item.category} · {item.modelName} ·{" "}
                      {new Date(item.time).toLocaleString()}
                    </small>
                  </div>

                  <span
                    className={`history-status ${formatHistoryTone(item)}`}
                  >
                    {formatHistoryStatus(item)}
                  </span>

                  <strong className="history-score">
                    {formatHistoryScore(item)}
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
            <span className="step-badge">COMBINED HISTORY</span>
          </div>

          <div className="stats-grid">
            <div className="stat-card">
              <div className="stat-top">
                <span>GOOD</span>
                <CheckCircle2 size={18} />
              </div>
              <h2 className="online-text">{approvedCount}</h2>
              <p>Approved by combined engine</p>
            </div>

            <div className="stat-card">
              <div className="stat-top">
                <span>DEFECTIVE</span>
                <AlertTriangle size={18} />
              </div>
              <h2>{defectCount}</h2>
              <p>Rejected by combined engine</p>
            </div>

            <div className="stat-card">
              <div className="stat-top">
                <span>REVIEW REQUIRED</span>
                <AlertCircle size={18} />
              </div>
              <h2>{reviewCount}</h2>
              <p>Uncertain or model disagreement</p>
            </div>

            <div className="stat-card">
              <div className="stat-top">
                <span>COMBINED DEFECT RATE</span>
                <Activity size={18} />
              </div>
              <h2>{defectRate}%</h2>
              <p>Across combined inspections</p>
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
          <span>VISION AI · COMBINED INDUSTRIAL DEFECT INSPECTION</span>
          <span>RESNET18 · SEGFORMER-B2 · PATCHCORE RESNET18</span>
        </footer>
      </main>
    </div>
  );
}

export default App;
