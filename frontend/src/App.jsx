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
} from "lucide-react";
import "./App.css";

const API_URL = "http://127.0.0.1:8000/predict";

function formatScore(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return "N/A";
  }

  return value.toFixed(6);
}

function formatPercentage(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return "N/A";
  }

  return `${(value * 100).toFixed(2)}%`;
}

function formatFileSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;

  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function getModelName(model) {
  switch (model) {
    case "patchcore":
      return "PatchCore";
    case "autoencoder":
      return "Autoencoder";
    case "unet":
      return "U-Net";
    default:
      return "AI Model";
  }
}

function Heatmap({ data, fixedScale = false }) {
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

    let min = fixedScale ? 0 : Infinity;
    let max = fixedScale ? 1 : -Infinity;

    if (!fixedScale) {
      for (let y = 0; y < sourceHeight; y++) {
        const row = data[y];

        if (!Array.isArray(row)) continue;

        for (let x = 0; x < sourceWidth; x++) {
          const value = Number(row[x]);

          if (!Number.isFinite(value)) continue;

          min = Math.min(min, value);
          max = Math.max(max, value);
        }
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

        const value = Number(data[sourceY]?.[sourceX]);

        if (!Number.isFinite(value)) continue;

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
  }, [data, fixedScale]);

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
  const [selectedModel, setSelectedModel] = useState("patchcore");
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
      if (preview) {
        URL.revokeObjectURL(preview);
      }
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

      const response = await fetch(
        `${API_URL}?model=${encodeURIComponent(selectedModel)}`,
        {
          method: "POST",
          body: formData,
        }
      );

      if (!response.ok) {
        let message = `Inspection failed with status ${response.status}.`;

        try {
          const errorData = await response.json();
          message = errorData.detail || message;
        } catch {
          message = `Inspection failed with status ${response.status}.`;
        }

        throw new Error(message);
      }

      const data = await response.json();

      const responseModel = data.model || selectedModel;

      const validPrediction =
        typeof data.prediction === "string" &&
        ["normal", "defective"].includes(data.prediction.toLowerCase());

      const validModelResponse =
        responseModel === "unet"
          ? Array.isArray(data.probability_map)
          : typeof data.anomaly_score === "number" &&
            Array.isArray(data.heatmap);

      if (!validPrediction || !validModelResponse) {
        throw new Error(
          "The backend returned an unexpected response. Please check the selected model and API."
        );
      }

      const inspection = {
        ...data,
        model: responseModel,
        filename: data.filename || file.name,
        time: new Date().toLocaleTimeString(),
      };

      setResult(inspection);

      setHistory((previous) =>
        [inspection, ...previous].slice(0, 8)
      );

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

  const isDefective =
    result?.prediction?.toLowerCase() === "defective";

  const activeModel = result?.model || selectedModel;

  const visualizationData =
    activeModel === "unet"
      ? result?.probability_map
      : result?.heatmap;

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
            {getModelName(activeModel)} Model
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
              <span className="online-dot" />
              Model loaded successfully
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

            <div className="stat-foot">
              Images analyzed in this session
            </div>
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

            <div className="model-selector">
              <label htmlFor="model-select">AI DETECTION MODEL</label>

              <select
                id="model-select"
                value={selectedModel}
                onChange={(event) => {
                  setSelectedModel(event.target.value);
                  setResult(null);
                  setError("");
                }}
              >
                <option value="patchcore">
                  PatchCore — Recommended
                </option>

                <option value="autoencoder">
                  Autoencoder
                </option>

                <option value="unet">
                  U-Net — Experimental Segmentation
                </option>
              </select>

              <p>Choose the model used to inspect your product image.</p>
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

                <h3>
                  {loading ? "Analyzing Image..." : "Awaiting Inspection"}
                </h3>

                <p>
                  {loading
                    ? `Your image is being processed by the ${getModelName(selectedModel)} model.`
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
                {activeModel === "unet" ? (
                  <div className="prediction-banner normal">
                    <Activity size={34} />
                    <div>
                      <span>EXPERIMENTAL SEGMENTATION</span>
                      <h3>Segmentation Result</h3>
                      <p>
                        The displayed regions represent predicted defect
                        probabilities. U-Net segmentation is experimental and
                        may flag regions in normal products. Do not treat this
                        result as a definitive normal or defective
                        classification.
                      </p>
                    </div>
                  </div>
                ) : (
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
                      <h3>
                        {isDefective
                          ? "Defective Product"
                          : "Normal Product"}
                      </h3>
                      <p>
                        {isDefective
                          ? "The anomaly score exceeds the configured threshold."
                          : "The anomaly score is within the configured threshold."}
                      </p>
                    </div>
                  </div>
                )}

                <div className="metric-box">
                  {activeModel === "unet" ? (
                    <>
                      <div>
                        <span>Defect Pixels</span>
                        <strong>
                          {result.defect_pixel_count ?? "N/A"}
                        </strong>
                      </div>

                      <div>
                        <span>Defect Area</span>
                        <strong>
                          {formatPercentage(result.defect_pixel_fraction)}
                        </strong>
                      </div>

                      <div className="secondary-metric">
                        <span>Max Probability</span>
                        <strong>
                          {formatScore(result.max_defect_probability)}
                        </strong>
                      </div>

                      <div className="secondary-metric">
                        <span>Probability Threshold</span>
                        <strong>
                          {formatScore(result.probability_threshold)}
                        </strong>
                      </div>
                    </>
                  ) : (
                    <>
                      <div>
                        <span>Anomaly Score</span>
                        <strong>
                          {formatScore(result.anomaly_score)}
                        </strong>
                      </div>

                      <div>
                        <span>Image Threshold</span>
                        <strong>
                          {formatScore(result.image_threshold)}
                        </strong>
                      </div>

                      <div className="secondary-metric">
                        <span>Pixel Threshold</span>
                        <strong>
                          {formatScore(result.pixel_threshold)}
                        </strong>
                      </div>

                      <div className="secondary-metric">
                        <span>Image Dimensions</span>
                        <strong>
                          {result.original_width && result.original_height
                            ? `${result.original_width} × ${result.original_height}`
                            : "Unavailable"}
                        </strong>
                      </div>
                    </>
                  )}
                </div>

                {activeModel === "unet" && (
                  <div className="result-footnote">
                    <AlertCircle size={15} />
                    Experimental segmentation result — not an official
                    untouched MVTec benchmark.
                  </div>
                )}

                {activeModel !== "unet" && (
                  <div className="result-footnote">
                    <CheckCircle2 size={15} />
                    Inspection completed successfully
                  </div>
                )}
              </div>
            )}
          </div>
        </section>

        <section className="panel visualization-panel">
          <div className="panel-heading visualization-heading">
            <div>
              <div className="section-kicker">STEP 03</div>
              <h2>Visual Analysis</h2>

              <p>
                Original product image and model-generated visual analysis.
              </p>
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
                  <div className="visual-label">
                    ORIGINAL IMAGE
                  </div>

                  <div className="visual-image-wrap">
                    <img src={preview} alt="Original product" />
                  </div>
                </div>

                <div className="visual-card">
                  <div className="visual-label">
                    {activeModel === "unet"
                      ? "SEGMENTATION PROBABILITY MAP"
                      : "ANOMALY HEATMAP"}

                    <span>
                      {activeModel === "patchcore"
                        ? "Feature-distance anomaly map"
                        : activeModel === "autoencoder"
                          ? "Reconstruction error"
                          : "Pixel-wise defect probability"}
                    </span>
                  </div>

                  <div className="visual-image-wrap heatmap-wrap">
                    <Heatmap
                      data={visualizationData}
                      fixedScale={activeModel === "unet"}
                    />
                  </div>
                </div>
              </div>

              <div className="heatmap-legend">
                {activeModel === "unet" ? "LOW PROBABILITY" : "LOW ANOMALY"}

                <div className="gradient-bar" />

                {activeModel === "unet"
                  ? "HIGH PROBABILITY"
                  : "HIGH ANOMALY"}
              </div>

              <p className="visual-disclaimer">
                {activeModel === "patchcore"
                  ? "Heatmap colors represent feature-distance anomaly scores. They highlight suspicious regions and are not definitive defect segmentation."
                  : activeModel === "autoencoder"
                    ? "Heatmap colors represent reconstruction error. They highlight areas of higher reconstruction error and are not definitive defect segmentation."
                    : "The probability map represents the U-Net model's predicted defect probability at each pixel. It is an experimental segmentation output, not a verified ground-truth mask."}
              </p>

              {activeModel === "unet" && (
                <p className="visual-disclaimer">
                  {result.note ||
                    "U-Net results are experimental and are not an official untouched MVTec AD benchmark."}
                </p>
              )}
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
                <div
                  className="history-row"
                  key={`${item.filename}-${index}`}
                >
                  <div className="history-file">
                    <FileImage size={17} />
                    <strong>{item.filename}</strong>
                  </div>

                  <span
                    className={`history-status ${
                      item.model === "unet"
                        ? "normal"
                        : item.prediction.toLowerCase() === "defective"
                          ? "defective"
                          : "normal"
                    }`}
                  >
                    {item.model === "unet"
                      ? "SEGMENTATION"
                      : item.prediction.toUpperCase()}
                  </span>

                  <span className="history-score">
                    {item.model === "unet"
                      ? formatPercentage(item.defect_pixel_fraction)
                      : formatScore(item.anomaly_score)}
                  </span>

                  <span className="history-time">
                    {item.time}
                  </span>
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