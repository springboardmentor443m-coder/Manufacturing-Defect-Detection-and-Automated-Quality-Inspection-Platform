
import { useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertCircle,
  ArrowRight,
  Bell,
  CheckCircle2,
  ChevronRight,
  Clock,
  Cpu,
  FileImage,
  FileUp,
  Gauge,
  HelpCircle,
  ImagePlus,
  Layers,
  LoaderCircle,
  LockKeyhole,
  ScanSearch,
  ShieldCheck,
  Sparkles,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import "./App.css";

const API_URL = "http://127.0.0.1:8000/predict";

function formatScore(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return "N/A";
  }
  return value.toFixed(6);
}

function formatFileSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function Heatmap({ data }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;

    if (!canvas || !Array.isArray(data) || data.length === 0) {
      return;
    }

    const sourceHeight = data.length;
    const sourceWidth = Array.isArray(data[0]) ? data[0].length : 0;

    if (!sourceWidth || !sourceHeight) return;

    const maxDimension = 450;
    const scale = Math.min(
      1,
      maxDimension / sourceWidth,
      maxDimension / sourceHeight
    );

    const width = Math.max(1, Math.floor(sourceWidth * scale));
    const height = Math.max(1, Math.floor(sourceHeight * scale));

    canvas.width = width;
    canvas.height = height;

    const context = canvas.getContext("2d");
    if (!context) return;

    let min = Infinity;
    let max = -Infinity;

    for (let y = 0; y < sourceHeight; y++) {
      const row = data[y];
      if (!Array.isArray(row)) continue;

      for (let x = 0; x < sourceWidth; x++) {
        const value = Number(row[x]);

        if (!Number.isFinite(value)) continue;

        if (value < min) min = value;
        if (value > max) max = value;
      }
    }

    if (!Number.isFinite(min) || !Number.isFinite(max)) return;

    const range = max - min || 1;
    const imageData = context.createImageData(width, height);

    for (let y = 0; y < height; y++) {
      const sourceY = Math.min(
        sourceHeight - 1,
        Math.floor((y / height) * sourceHeight)
      );

      for (let x = 0; x < width; x++) {
        const sourceX = Math.min(
          sourceWidth - 1,
          Math.floor((x / width) * sourceWidth)
        );

        const value = Number(data[sourceY][sourceX]);
        const normalized = Math.max(
          0,
          Math.min(1, (value - min) / range)
        );

        let red;
        let green;
        let blue;

        if (normalized < 0.33) {
          const t = normalized / 0.33;
          red = 0;
          green = Math.round(100 + 155 * t);
          blue = 255;
        } else if (normalized < 0.66) {
          const t = (normalized - 0.33) / 0.33;
          red = Math.round(255 * t);
          green = 255;
          blue = Math.round(255 * (1 - t));
        } else {
          const t = (normalized - 0.66) / 0.34;
          red = 255;
          green = Math.round(255 * (1 - t));
          blue = 0;
        }

        const offset = (y * width + x) * 4;

        imageData.data[offset] = red;
        imageData.data[offset + 1] = green;
        imageData.data[offset + 2] = blue;
        imageData.data[offset + 3] = 230;
      }
    }

    context.putImageData(imageData, 0, 0);
  }, [data]);

  if (!Array.isArray(data) || data.length === 0) {
    return (
      <div className="visual-empty">
        <Activity size={20} />
        Heatmap unavailable
      </div>
    );
  }

  return <canvas ref={canvasRef} className="heatmap-canvas" />;
}

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [history, setHistory] = useState([]);
  const [inspectionCount, setInspectionCount] = useState(0);

  const inputRef = useRef(null);
  const dragActive = useRef(false);

  useEffect(() => {
    return () => {
      if (preview) URL.revokeObjectURL(preview);
    };
  }, [preview]);

  function selectFile(selectedFile) {
    if (!selectedFile) return;

    if (!selectedFile.type.startsWith("image/")) {
      setError("Please select a valid image file.");
      return;
    }

    if (selectedFile.size > 15 * 1024 * 1024) {
      setError("Image size must be less than 15 MB.");
      return;
    }

    setFile(selectedFile);
    setPreview(URL.createObjectURL(selectedFile));
    setResult(null);
    setError("");
  }

  function handleFileChange(event) {
    selectFile(event.target.files?.[0]);
    event.target.value = "";
  }

  function handleDrop(event) {
    event.preventDefault();
    dragActive.current = false;
    selectFile(event.dataTransfer.files?.[0]);
  }

  function removeFile() {
    setFile(null);
    setPreview("");
    setResult(null);
    setError("");

    if (inputRef.current) {
      inputRef.current.value = "";
    }
  }

  async function runInspection() {
    if (!file || loading) return;

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const formData = new FormData();
      formData.append("file", file);

      const response = await fetch(API_URL, {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        let message = `Inspection failed with status ${response.status}.`;

        try {
          const errorData = await response.json();
          message = errorData.detail || message;
        } catch {
          // Keep the original error message.
        }

        throw new Error(message);
      }

      const data = await response.json();

      if (
        !data.prediction ||
        typeof data.anomaly_score !== "number"
      ) {
        throw new Error("The backend returned an unexpected response.");
      }

      const inspection = {
        ...data,
        filename: data.filename || file.name,
        time: new Date().toLocaleTimeString(),
      };

      setResult(inspection);
      setHistory((previous) => [inspection, ...previous].slice(0, 8));
      setInspectionCount((count) => count + 1);
    } catch (err) {
      console.error("Inspection error:", err);

      setError(
        err.message ||
          "Unable to complete inspection. Check whether the backend is running."
      );
    } finally {
      setLoading(false);
    }
  }

  const isDefective = result?.prediction?.toLowerCase() === "defective";

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">
            <ScanSearch size={26} />
          </div>
          <div>
            <h2>
              VisionInspect<span>AI</span>
            </h2>
            <p>INTELLIGENT QUALITY CONTROL</p>
          </div>
        </div>

        <div className="sidebar-label">WORKSPACE</div>

        <div className="nav-item active">
          <Layers size={20} />
          Inspection Center
          <ChevronRight className="nav-arrow" size={17} />
        </div>

        <div className="nav-item">
          <Activity size={20} />
          Analysis Overview
        </div>

        <div className="sidebar-label system-label">SYSTEM</div>

        <div className="system-card">
          <div className="system-heading">
            <span className="online-dot" />
            System Status
            <span className="online-text">ONLINE</span>
          </div>

          <div className="system-detail">
            <Cpu size={16} />
            Inference Engine
            <strong>CPU</strong>
          </div>

          <div className="system-detail">
            <ShieldCheck size={16} />
            Model Status
            <strong>Loaded</strong>
          </div>
        </div>

        <div className="sidebar-bottom">
          <div className="sidebar-help">
            <HelpCircle size={19} />
            Help &amp; Documentation
          </div>

          <div className="profile">
            <div className="profile-avatar">VI</div>
            <div>
              <strong>VisionInspect</strong>
              <span>Inspection Console</span>
            </div>
          </div>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumb">
            Workspace
            <ChevronRight size={15} />
            <strong>Inspection Center</strong>
          </div>

          <div className="topbar-right">
            <div className="live-indicator">
              <span className="online-dot" />
              Live System
            </div>
            <div className="topbar-divider" />
            <div className="date-label">
              <Clock size={16} />
              {new Date().toLocaleDateString()}
            </div>
          </div>
        </header>

        <section className="page-heading">
          <div>
            <div className="eyebrow">
              <Sparkles size={14} />
              AI-POWERED QUALITY ASSURANCE
            </div>

            <h1>Inspection Center</h1>

            <p>
              Detect visual anomalies and inspect product quality with deep
              learning.
            </p>
          </div>

          <div className="model-badge">
            <span className="online-dot" />
            Autoencoder Model
            <span className="version">v1.0</span>
          </div>
        </section>

        <section className="stats-grid">
          <div className="stat-card">
            <div className="stat-top">
              MODEL STATUS
              <div className="stat-icon green">
                <ShieldCheck size={22} />
              </div>
            </div>
            <div className="stat-value">Active</div>
            <div className="stat-foot">
              <span className="online-dot" /> Model loaded successfully
            </div>
          </div>

          <div className="stat-card">
            <div className="stat-top">
              DEVICE
              <div className="stat-icon blue">
                <Cpu size={22} />
              </div>
            </div>
            <div className="stat-value">CPU</div>
            <div className="stat-foot">Local inference environment</div>
          </div>

          <div className="stat-card">
            <div className="stat-top">
              INSPECTIONS THIS SESSION
              <div className="stat-icon purple">
                <ScanSearch size={22} />
              </div>
            </div>
            <div className="stat-value">
              {String(inspectionCount).padStart(2, "0")}
            </div>
            <div className="stat-foot">Images analyzed in this session</div>
          </div>

          <div className="stat-card">
            <div className="stat-top">
              INSPECTION CATEGORY
              <div className="stat-icon orange">
                <Gauge size={22} />
              </div>
            </div>
            <div className="stat-value">Bottle</div>
            <div className="stat-foot">MVTec AD dataset</div>
          </div>
        </section>

        <section className="workspace-grid">
          <div className="panel">
            <div className="panel-heading">
              <div>
                <div className="section-kicker">STEP 01</div>
                <h2>Upload Product Image</h2>
                <p>Select an image to begin anomaly inspection.</p>
              </div>
              <div className="heading-icon">
                <ImagePlus size={22} />
              </div>
            </div>

            <input
              ref={inputRef}
              type="file"
              accept="image/jpeg,image/png,image/webp"
              hidden
              onChange={handleFileChange}
            />

            <div
              className={`upload-zone ${preview ? "has-image" : ""}`}
              onClick={() => inputRef.current?.click()}
              onDragOver={(event) => {
                event.preventDefault();
                dragActive.current = true;
              }}
              onDragLeave={() => {
                dragActive.current = false;
              }}
              onDrop={handleDrop}
              role="button"
              tabIndex={0}
              onKeyDown={(event) => {
                if (event.key === "Enter" || event.key === " ") {
                  inputRef.current?.click();
                }
              }}
            >
              {preview ? (
                <img
                  src={preview}
                  alt="Selected bottle"
                  className="preview-image"
                />
              ) : (
                <>
                  <div className="upload-icon">
                    <Upload size={27} />
                  </div>
                  <h3>Drop your image here</h3>
                  <p>
                    or <span>browse files</span> from your computer
                  </p>
                  <div className="file-types">
                    <FileImage size={15} />
                    JPG, JPEG, PNG, WEBP
                  </div>
                </>
              )}
            </div>

            {file && (
              <div className="selected-file">
                <div className="file-icon">
                  <FileImage size={19} />
                </div>
                <div className="file-info">
                  <strong>{file.name}</strong>
                  <span>{formatFileSize(file.size)}</span>
                </div>
                <button
                  className="icon-button"
                  onClick={removeFile}
                  type="button"
                  aria-label="Remove selected image"
                >
                  <Trash2 size={17} />
                </button>
              </div>
            )}

            <button
              className="inspect-button"
              onClick={runInspection}
              disabled={!file || loading}
              type="button"
            >
              {loading ? (
                <>
                  <LoaderCircle size={18} className="spin" />
                  Analyzing Image...
                </>
              ) : (
                <>
                  <ScanSearch size={18} />
                  Run AI Inspection
                  <ArrowRight size={16} />
                </>
              )}
            </button>

            {error && (
              <div className="error-message">
                <AlertCircle size={17} />
                {error}
              </div>
            )}

            <div className="secure-note">
              <LockKeyhole size={13} />
              Image processed locally by your inspection model.
            </div>
          </div>

          <div className="panel">
            <div className="panel-heading">
              <div>
                <div className="section-kicker">STEP 02</div>
                <h2>Inspection Results</h2>
                <p>AI-generated anomaly assessment.</p>
              </div>
              <div className="heading-icon">
                <Activity size={22} />
              </div>
            </div>

            {!result ? (
              <div className="empty-result">
                <div className="empty-illustration">
                  <ScanSearch size={38} />
                </div>
                <h3>{loading ? "Analyzing Image..." : "Awaiting Inspection"}</h3>
                <p>
                  {loading
                    ? "Your image is being processed by the autoencoder model."
                    : "Upload a product image and run AI inspection to view its analysis here."}
                </p>
                <div className="empty-steps">
                  <span>01</span> Upload image
                  <ChevronRight size={13} />
                  <span>02</span> Analyze
                  <ChevronRight size={13} />
                  <span>03</span> Results
                </div>
              </div>
            ) : (
              <div className="result-content">
                <div
                  className={`prediction-banner ${
                    isDefective ? "defective" : "normal"
                  }`}
                >
                  {isDefective ? (
                    <AlertCircle size={34} />
                  ) : (
                    <CheckCircle2 size={34} />
                  )}
                  <div>
                    <span>INSPECTION PREDICTION</span>
                    <h3>{isDefective ? "Defective Product" : "Normal Product"}</h3>
                    <p>
                      {isDefective
                        ? "Anomaly score exceeds the configured threshold."
                        : "Anomaly score is within the configured threshold."}
                    </p>
                  </div>
                </div>

                <div className="metric-box">
                  <div>
                    <span>Anomaly Score</span>
                    <strong>{formatScore(result.anomaly_score)}</strong>
                  </div>
                  <div>
                    <span>Image Threshold</span>
                    <strong>{formatScore(result.image_threshold)}</strong>
                  </div>
                  <div className="secondary-metric">
                    <span>Pixel Threshold</span>
                    <strong>{formatScore(result.pixel_threshold)}</strong>
                  </div>
                  <div className="secondary-metric">
                    <span>Image Dimensions</span>
                    <strong>
                      {result.original_width && result.original_height
                        ? `${result.original_width} × ${result.original_height}`
                        : "Available in API"}
                    </strong>
                  </div>
                </div>

                <div className="result-footnote">
                  <CheckCircle2 size={15} />
                  Inspection completed successfully
                </div>
              </div>
            )}
          </div>
        </section>

        <section className="panel visualization-panel">
          <div className="panel-heading visualization-heading">
            <div>
              <div className="section-kicker">STEP 03</div>
              <h2>Visual Analysis</h2>
              <p>Original product image and reconstruction-error heatmap.</p>
            </div>

            {result && (
              <div className="analysis-ready">
                <CheckCircle2 size={15} />
                ANALYSIS COMPLETE
              </div>
            )}
          </div>

          {result && preview ? (
            <>
              <div className="visual-grid">
                <div className="visual-card">
                  <div className="visual-label">ORIGINAL IMAGE</div>
                  <div className="visual-image-wrap">
                    <img src={preview} alt="Original product" />
                  </div>
                </div>

                <div className="visual-card">
                  <div className="visual-label">
                    ANOMALY HEATMAP
                    <span>Reconstruction error</span>
                  </div>
                  <div className="visual-image-wrap heatmap-wrap">
                    <Heatmap data={result.heatmap} />
                  </div>
                </div>
              </div>

              <div className="heatmap-legend">
                LOW ERROR
                <div className="gradient-bar" />
                HIGH ERROR
              </div>

              <p className="visual-disclaimer">
                Heatmap colors represent reconstruction error. They indicate
                areas of higher model error and are not definitive defect
                segmentation.
              </p>
            </>
          ) : (
            <div className="visual-empty">
              <ImagePlus size={20} />
              Visual analysis will appear after an inspection.
            </div>
          )}
        </section>

        <section className="panel history-panel">
          <div className="panel-heading history-heading">
            <div>
              <div className="section-kicker">ACTIVITY LOG</div>
              <h2>Recent Inspections</h2>
              <p>Inspection records from this browser session.</p>
            </div>
            <div className="history-count">
              {history.length} RECORDS
            </div>
          </div>

          {history.length === 0 ? (
            <div className="history-empty">
              <Bell size={17} />
              No inspection history yet. Run your first inspection to get started.
            </div>
          ) : (
            <div className="history-list">
              {history.map((item, index) => (
                <div className="history-row" key={`${item.filename}-${index}`}>
                  <div className="history-file">
                    <FileImage size={17} />
                    <strong>{item.filename}</strong>
                  </div>

                  <span
                    className={`history-status ${
                      item.prediction.toLowerCase() === "defective"
                        ? "defective"
                        : "normal"
                    }`}
                  >
                    {item.prediction.toUpperCase()}
                  </span>

                  <span className="history-score">
                    {formatScore(item.anomaly_score)}
                  </span>

                  <span className="history-time">{item.time}</span>
                </div>
              ))}
            </div>
          )}
        </section>

        <footer className="footer">
          <span>
            VISIONINSPECT AI <span className="footer-dot">●</span> QUALITY
            INTELLIGENCE
          </span>
          <span>POWERED BY DEEP LEARNING</span>
        </footer>
      </main>
    </div>
  );
}

export default App;
