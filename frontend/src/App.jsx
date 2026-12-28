import { useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertCircle,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Cpu,
  Database,
  FileImage,
  FlaskConical,
  Info,
  Layers,
  LayoutDashboard,
  LoaderCircle,
  LockKeyhole,
  LogOut,
  ScanSearch,
  ShieldCheck,
  Target,
  Trash2,
  Upload,
} from "lucide-react";
import "./App.css";

const API_URL = (import.meta.env.VITE_API_URL || "/api").replace(/\/+$/, "");
const MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024;
const ALLOWED_EXTENSIONS = /\.(png|jpe?g|webp|bmp|tiff?)$/i;

function formatScore(value, digits = 5) {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return "N/A";
  }
  return value.toFixed(digits);
}

function formatPercent(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return "N/A";
  }
  return `${value.toFixed(2)}%`;
}

function formatFileSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatDuration(ms) {
  if (typeof ms !== "number" || !Number.isFinite(ms)) return "—";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(2)} s`;
}

async function parseJsonSafe(response) {
  const text = await response.text();
  if (!text) return null;
  try {
    return JSON.parse(text);
  } catch {
    return { detail: text.slice(0, 200) };
  }
}

function friendlyNetworkError(err, fallback) {
  const message = err?.message || "";
  if (err instanceof TypeError && /fetch/i.test(message)) {
    return `Cannot reach backend API (${API_URL}). Make sure FastAPI is running on http://127.0.0.1:8000.`;
  }
  return message || fallback;
}

function ModelStatusBadge({ state, prediction }) {
  if (state === "loading") {
    return (
      <span className="m-badge running">
        <LoaderCircle size={12} className="spin" />
        RUNNING
      </span>
    );
  }
  if (state === "error") {
    return (
      <span className="m-badge error">
        <AlertCircle size={12} />
        ERROR
      </span>
    );
  }
  if (state === "ok" && prediction) {
    const isDef = prediction === "defective";
    return (
      <span className={`m-badge ${isDef ? "defective" : "normal"}`}>
        {isDef ? <AlertCircle size={12} /> : <CheckCircle2 size={12} />}
        {prediction.toUpperCase()}
      </span>
    );
  }
  return <span className="m-badge idle">READY</span>;
}

function AutoencoderCard({ data, loading }) {
  const [view, setView] = useState("overlay");
  const isOk = data?.status === "ok";
  const isError = data?.status === "error";

  const visualSrc = isOk
    ? view === "heatmap"
      ? data.heatmap_image
      : view === "recon"
        ? data.reconstruction_image
        : data.overlay_image
    : null;

  return (
    <article className={`model-card ${isError ? "has-error" : ""}`}>
      <div className="model-card-head">
        <div>
          <h3>Autoencoder</h3>
          <span className="model-subtitle">Reconstruction-based</span>
        </div>
        <ModelStatusBadge
          state={loading ? "loading" : data?.status}
          prediction={data?.prediction}
        />
      </div>

      <div className="visual-tabs" role="tablist" aria-label="Autoencoder view">
        {[
          ["overlay", "Overlay"],
          ["heatmap", "Heatmap"],
          ["recon", "Recon"],
        ].map(([key, label]) => (
          <button
            key={key}
            type="button"
            className={`v-tab ${view === key ? "active" : ""}`}
            onClick={() => setView(key)}
            disabled={!isOk}
          >
            {label}
          </button>
        ))}
      </div>

      <div className="model-visual">
        {loading ? (
          <div className="visual-state">
            <LoaderCircle size={22} className="spin" />
            <span>Reconstructing...</span>
          </div>
        ) : isError ? (
          <div className="visual-state error-state">
            <AlertTriangle size={22} />
            <strong>Model failed</strong>
            <small>{data.error || "Unknown inference error."}</small>
          </div>
        ) : visualSrc ? (
          <img src={visualSrc} alt={`Autoencoder ${view}`} />
        ) : (
          <div className="visual-state">
            <Layers size={22} />
            <span>Awaiting inspection</span>
          </div>
        )}
      </div>

      <div className="model-metrics">
        <div>
          <span>Anomaly Score</span>
          <strong>{isOk ? formatScore(data.anomaly_score, 6) : "—"}</strong>
        </div>
        <div>
          <span>Image Threshold</span>
          <strong>{isOk ? formatScore(data.image_threshold, 6) : "—"}</strong>
        </div>
        <div>
          <span>Pixel Threshold</span>
          <strong>{isOk ? formatScore(data.pixel_threshold, 6) : "—"}</strong>
        </div>
        <div>
          <span>Inference Time</span>
          <strong>{isOk ? formatDuration(data.execution_time_ms) : "—"}</strong>
        </div>
      </div>

      <div className="model-foot">MSE reconstruction error · 128×128 RGB</div>
    </article>
  );
}

function PatchCoreCard({ data, loading }) {
  const [view, setView] = useState("overlay");
  const isOk = data?.status === "ok";
  const isError = data?.status === "error";

  const visualSrc = isOk
    ? view === "heatmap"
      ? data.heatmap_image
      : data.overlay_image
    : null;

  return (
    <article className={`model-card primary-model ${isError ? "has-error" : ""}`}>
      <div className="model-card-head">
        <div>
          <h3>
            PatchCore <span className="pill-primary">PRIMARY</span>
          </h3>
          <span className="model-subtitle">Feature-based (ResNet-18)</span>
        </div>
        <ModelStatusBadge
          state={loading ? "loading" : data?.status}
          prediction={data?.prediction}
        />
      </div>

      <div className="visual-tabs" role="tablist" aria-label="PatchCore view">
        {[
          ["overlay", "Overlay"],
          ["heatmap", "Heatmap"],
        ].map(([key, label]) => (
          <button
            key={key}
            type="button"
            className={`v-tab ${view === key ? "active" : ""}`}
            onClick={() => setView(key)}
            disabled={!isOk}
          >
            {label}
          </button>
        ))}
      </div>

      <div className="model-visual">
        {loading ? (
          <div className="visual-state">
            <LoaderCircle size={22} className="spin" />
            <span>Extracting features...</span>
          </div>
        ) : isError ? (
          <div className="visual-state error-state">
            <AlertTriangle size={22} />
            <strong>Model failed</strong>
            <small>{data.error || "Unknown inference error."}</small>
          </div>
        ) : visualSrc ? (
          <img src={visualSrc} alt={`PatchCore ${view}`} />
        ) : (
          <div className="visual-state">
            <Target size={22} />
            <span>Awaiting inspection</span>
          </div>
        )}
      </div>

      <div className="model-metrics">
        <div>
          <span>Anomaly Score</span>
          <strong>{isOk ? formatScore(data.anomaly_score, 5) : "—"}</strong>
        </div>
        <div>
          <span>Image Threshold</span>
          <strong>{isOk ? formatScore(data.image_threshold, 5) : "—"}</strong>
        </div>
        <div>
          <span>Pixel Threshold</span>
          <strong>{isOk ? formatScore(data.pixel_threshold, 5) : "—"}</strong>
        </div>
        <div>
          <span>Inference Time</span>
          <strong>{isOk ? formatDuration(data.execution_time_ms) : "—"}</strong>
        </div>
      </div>

      <div className="model-foot">Memory-bank distance · 99th-pct pixel threshold</div>
    </article>
  );
}

function UNetCard({ data, loading }) {
  const [view, setView] = useState("overlay");
  const isOk = data?.status === "ok";
  const isError = data?.status === "error";

  const visualSrc = isOk
    ? view === "prob"
      ? data.probability_map_image
      : view === "mask"
        ? data.mask_image
        : data.overlay_image
    : null;

  return (
    <article className={`model-card experimental-model ${isError ? "has-error" : ""}`}>
      <div className="model-card-head">
        <div>
          <h3>
            U-Net <span className="pill-exp">EXPERIMENTAL</span>
          </h3>
          <span className="model-subtitle">Defect segmentation</span>
        </div>
        <ModelStatusBadge
          state={loading ? "loading" : data?.status}
          prediction={data?.prediction}
        />
      </div>

      <div className="visual-tabs" role="tablist" aria-label="U-Net view">
        {[
          ["overlay", "Overlay"],
          ["prob", "Prob Map"],
          ["mask", "Mask"],
        ].map(([key, label]) => (
          <button
            key={key}
            type="button"
            className={`v-tab ${view === key ? "active" : ""}`}
            onClick={() => setView(key)}
            disabled={!isOk}
          >
            {label}
          </button>
        ))}
      </div>

      <div className="model-visual">
        {loading ? (
          <div className="visual-state">
            <LoaderCircle size={22} className="spin" />
            <span>Segmenting...</span>
          </div>
        ) : isError ? (
          <div className="visual-state error-state">
            <AlertTriangle size={22} />
            <strong>Model failed</strong>
            <small>{data.error || "Unknown inference error."}</small>
          </div>
        ) : visualSrc ? (
          <img src={visualSrc} alt={`U-Net ${view}`} />
        ) : (
          <div className="visual-state">
            <FlaskConical size={22} />
            <span>Awaiting inspection</span>
          </div>
        )}
      </div>

      <div className="model-metrics">
        <div>
          <span>Defect Area</span>
          <strong>{isOk ? formatPercent(data.defect_percentage) : "—"}</strong>
        </div>
        <div>
          <span>Defect Pixels</span>
          <strong>
            {isOk ? `${data.defect_pixel_count} / ${data.total_pixels}` : "—"}
          </strong>
        </div>
        <div>
          <span>Max Pixel Prob</span>
          <strong>{isOk ? formatScore(data.max_defect_probability, 4) : "—"}</strong>
        </div>
        <div>
          <span>Prob Threshold</span>
          <strong>{isOk ? formatScore(data.probability_threshold, 2) : "—"}</strong>
        </div>
      </div>

      <div className="model-foot exp-foot">
        Experimental · Internal test split (not official MVTec benchmark)
      </div>
    </article>
  );
}

function AboutPage({ onBack }) {
  return (
    <div className="about-page">
      <div className="about-hero">
        <div>
          <div className="about-kicker">PROJECT DOCUMENTATION</div>
          <h1>VisionInspect-AI</h1>
          <p>
            Manufacturing Defect Detection and Automated Quality Inspection
            Platform powered by multi-model deep learning on the MVTec AD Bottle
            dataset.
          </p>
        </div>
        <button type="button" className="btn-secondary" onClick={onBack}>
          <LayoutDashboard size={15} />
          Back to Dashboard
        </button>
      </div>

      <div className="about-grid">
        <section className="about-card">
          <h2>1. Project Overview</h2>
          <p>
            VisionInspect-AI is an automated visual quality inspection console
            that analyzes a single uploaded bottle image with three deep
            learning models in one inspection pass: <strong>Autoencoder</strong>,{" "}
            <strong>PatchCore</strong>, and experimental <strong>U-Net</strong>.
            The system combines anomaly detection with experimental pixel-level
            segmentation and presents a transparent, unified inspection verdict
            on one desktop screen.
          </p>
        </section>

        <section className="about-card">
          <h2>2. Problem Statement</h2>
          <p>
            Manual visual inspection on manufacturing lines is slow, fatiguing,
            and prone to human inconsistency when detecting subtle cracks, chips,
            or contamination. Furthermore, defective samples are rare in real
            production environments, making it critical to detect anomalies
            primarily from normal product data while clearly communicating model
            uncertainty and disagreements.
          </p>
        </section>

        <section className="about-card">
          <h2>3. Project Objectives</h2>
          <ul>
            <li>Detect defective bottles using normal-trained anomaly models.</li>
            <li>Execute Autoencoder, PatchCore, and U-Net together from one upload.</li>
            <li>Visualize anomaly heatmaps, reconstructions, and segmentation masks.</li>
            <li>Provide a defensible overall verdict without averaging incompatible scores.</li>
            <li>Flag disagreements and model errors clearly for human operators.</li>
          </ul>
        </section>

        <section className="about-card">
          <h2>4. Dataset Information</h2>
          <div className="dataset-stats">
            <div>
              <strong>MVTec AD</strong>
              <span>Benchmark Dataset</span>
            </div>
            <div>
              <strong>Bottle</strong>
              <span>Product Category</span>
            </div>
            <div>
              <strong>209</strong>
              <span>Normal Train (167 fit / 42 val)</span>
            </div>
            <div>
              <strong>20</strong>
              <span>Normal Test Images</span>
            </div>
            <div>
              <strong>63</strong>
              <span>Defective Test Images</span>
            </div>
            <div>
              <strong>83</strong>
              <span>Total Official Test</span>
            </div>
          </div>
          <p className="about-note">
            <strong>Defect types:</strong> <code>broken_large</code> (20 images),{" "}
            <code>broken_small</code> (22 images), and <code>contamination</code>{" "}
            (21 images). Each defective test image includes a ground-truth binary
            mask. The original dataset is read-only and never modified.
          </p>
        </section>
      </div>

      <section className="about-card">
        <h2>5. Models &amp; Recorded Evaluation Results</h2>
        <div className="table-wrap">
          <table className="about-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>Approach</th>
                <th>Training Data</th>
                <th>Image F1 / AUROC</th>
                <th>Pixel F1 / AUROC</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>Autoencoder</strong></td>
                <td>Reconstruction error (4-layer Conv AE, 128×128 RGB, MSE)</td>
                <td>167 normal train images (42 val for 95th-pct thresholds)</td>
                <td>76.92% / 87.38%</td>
                <td>22.97% / 79.17%</td>
                <td><span className="tag-ok">Official</span></td>
              </tr>
              <tr>
                <td><strong>PatchCore</strong></td>
                <td>Feature-based nearest-neighbor distance (ResNet-18 memory bank)</td>
                <td>Normal bottle images (95th-pct image, 99th-pct pixel threshold)</td>
                <td>98.41% / 99.68%</td>
                <td>45.84% / 97.73%*</td>
                <td><span className="tag-primary">Primary</span></td>
              </tr>
              <tr>
                <td><strong>U-Net</strong></td>
                <td>Supervised defect segmentation (BCE + Dice loss, 0.50 threshold)</td>
                <td>37 images from internal split of 63 defective test images (13 val / 13 test)</td>
                <td>—</td>
                <td>57.99% Dice / 40.84% IoU**</td>
                <td><span className="tag-exp">Experimental</span></td>
              </tr>
            </tbody>
          </table>
        </div>
        <p className="about-footnote">
          * PatchCore pixel F1 improved from 33.85% (95th-percentile threshold
          0.2589) to 45.84% (99th-percentile threshold 0.3193) with 99.42% recall.
          <br />
          ** <strong>Important:</strong> U-Net segmentation is{" "}
          <strong>experimental</strong> and uses an internal split of labeled
          MVTec bottle test images (37 train, 13 val, 13 held-out test). It is{" "}
          <strong>not</strong> an official untouched MVTec benchmark result, and
          no normal bottles were included in U-Net training.
        </p>
      </section>

      <section className="about-card">
        <h2>6. Combined Inspection Verdict Rule</h2>
        <p>
          Raw numeric outputs from the three models sit on completely different
          scales — Autoencoder MSE (~0.002), PatchCore L2 feature distance
          (~0.47), and U-Net pixel probability (0–1) — so they are{" "}
          <strong>never averaged</strong>, and no fabricated confidence
          percentages are displayed.
        </p>
        <ul>
          <li>
            <strong>Primary consensus (OR rule):</strong> Using the two official
            normal-trained anomaly detectors (Autoencoder and PatchCore), if{" "}
            <em>either</em> flags the image as defective, the overall verdict is{" "}
            <strong>DEFECTIVE</strong> (conservative quality-control policy to
            reduce missed defects). If both predict normal, the verdict is{" "}
            <strong>NORMAL</strong>.
          </li>
          <li>
            <strong>Disagreement reporting:</strong> Whenever Autoencoder and
            PatchCore disagree — or when experimental U-Net diverges from the
            primary consensus — the dashboard explicitly flags the disagreement
            for manual review.
          </li>
          <li>
            <strong>Incomplete handling:</strong> If any model fails to run, its
            card displays the error while the other models still finish. The
            overall banner is marked <strong>INCOMPLETE</strong>. If both
            primary detectors fail, no normal/defective verdict is issued.
          </li>
        </ul>
      </section>

      <div className="about-grid">
        <section className="about-card">
          <h2>7. Technologies Used</h2>
          <div className="tech-chips">
            <span>Python 3.12</span>
            <span>PyTorch (CPU)</span>
            <span>Torchvision</span>
            <span>FastAPI</span>
            <span>Uvicorn</span>
            <span>React 19</span>
            <span>Vite</span>
            <span>Computer Vision</span>
            <span>Deep Learning</span>
            <span>JWT + Argon2 Auth</span>
            <span>NumPy &amp; Pillow</span>
            <span>scikit-learn</span>
          </div>
        </section>

        <section className="about-card">
          <h2>8. System Workflow</h2>
          <div className="workflow-strip">
            <div className="wf-step"><strong>1</strong><span>Auth Login</span></div>
            <ArrowRight size={14} />
            <div className="wf-step"><strong>2</strong><span>Upload Image</span></div>
            <ArrowRight size={14} />
            <div className="wf-step"><strong>3</strong><span>128×128 Prep</span></div>
            <ArrowRight size={14} />
            <div className="wf-step"><strong>4</strong><span>AE → PC → U-Net</span></div>
            <ArrowRight size={14} />
            <div className="wf-step"><strong>5</strong><span>Consensus &amp; UI</span></div>
          </div>
          <p className="about-note">
            Inference runs sequentially on CPU under a thread lock with
            controlled lazy loading so models are not reloaded unnecessarily on
            every inspection and memory spikes are avoided.
          </p>
        </section>
      </div>

      <section className="about-card">
        <h2>9. Limitations &amp; Future Improvements</h2>
        <ul>
          <li>
            <strong>Single category scope:</strong> Currently trained and
            validated on the MVTec AD <em>bottle</em> category only.
          </li>
          <li>
            <strong>Resolution constraint:</strong> Inputs are resized to
            128×128, which can soften very fine cracks or small contamination
            spots.
          </li>
          <li>
            <strong>Autoencoder edge sensitivity &amp; recall:</strong>{" "}
            Reconstructions slightly blur sharp bottle edges and miss 23 of 63
            defective test images (63.49% recall).
          </li>
          <li>
            <strong>Experimental U-Net:</strong> Trained on only 37 defective
            images from an internal test split; may highlight false-positive
            regions on normal bottles.
          </li>
          <li>
            <strong>Future work:</strong> Higher-resolution (256×256) models,
            data augmentation, SSIM-augmented autoencoder loss, multi-category
            support across all 15 MVTec AD categories, and calibrated anomaly
            scoring.
          </li>
        </ul>
      </section>
    </div>
  );
}

function App() {
  const [token, setToken] = useState(
    () => sessionStorage.getItem("visioninspect_token") || ""
  );
  const [username, setUsername] = useState(
    () => sessionStorage.getItem("visioninspect_username") || ""
  );
  const [loginUsername, setLoginUsername] = useState("");
  const [loginPassword, setLoginPassword] = useState("");
  const [loginLoading, setLoginLoading] = useState(false);
  const [loginError, setLoginError] = useState("");

  const [page, setPage] = useState("dashboard");
  const [health, setHealth] = useState({ status: "checking", device: "cpu" });

  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [history, setHistory] = useState([]);

  const inputRef = useRef(null);

  useEffect(() => {
    let active = true;
    async function checkHealth() {
      try {
        const res = await fetch(`${API_URL}/health`);
        if (!res.ok) throw new Error("Unhealthy");
        const data = await res.json();
        if (active) setHealth(data);
      } catch {
        if (active) setHealth({ status: "offline", device: "—" });
      }
    }
    checkHealth();
    return () => {
      active = false;
    };
  }, [token]);

  useEffect(() => {
    return () => {
      if (preview && preview.startsWith("blob:")) {
        URL.revokeObjectURL(preview);
      }
    };
  }, [preview]);

  function selectFile(selectedFile) {
    if (!selectedFile) return;

    const validMime = selectedFile.type.startsWith("image/");
    const validExt = ALLOWED_EXTENSIONS.test(selectedFile.name || "");
    if (!validMime && !validExt) {
      setError("Please select a valid image file (PNG, JPG, WEBP, BMP, TIFF).");
      return;
    }

    if (selectedFile.size > MAX_FILE_SIZE_BYTES) {
      setError("Image size must be less than 15 MB.");
      return;
    }

    const url = URL.createObjectURL(selectedFile);
    setFile(selectedFile);
    setPreview(url);
    setResult(null);
    setError("");
  }

  function handleFileChange(event) {
    selectFile(event.target.files?.[0]);
    event.target.value = "";
  }

  function handleDrop(event) {
    event.preventDefault();
    selectFile(event.dataTransfer.files?.[0]);
  }

  function removeFile() {
    setFile(null);
    setPreview("");
    setResult(null);
    setError("");
    if (inputRef.current) inputRef.current.value = "";
  }

  async function handleLogin(event) {
    event.preventDefault();
    if (loginLoading) return;

    setLoginLoading(true);
    setLoginError("");

    try {
      const response = await fetch(`${API_URL}/auth/login`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          username: loginUsername.trim(),
          password: loginPassword,
        }),
      });

      const data = await parseJsonSafe(response);
      if (!response.ok) {
        throw new Error(
          data?.detail || `Login failed (HTTP ${response.status}). Check your credentials.`
        );
      }

      if (!data?.access_token) {
        throw new Error("Backend did not return an access token.");
      }

      sessionStorage.setItem("visioninspect_token", data.access_token);
      sessionStorage.setItem("visioninspect_username", data.username || loginUsername.trim());

      setToken(data.access_token);
      setUsername(data.username || loginUsername.trim());
      setLoginPassword("");
      setLoginError("");
      setPage("dashboard");
    } catch (err) {
      setLoginError(
        friendlyNetworkError(err, "Unable to log in. Check the backend server.")
      );
    } finally {
      setLoginLoading(false);
    }
  }

  function handleLogout() {
    sessionStorage.removeItem("visioninspect_token");
    sessionStorage.removeItem("visioninspect_username");
    setToken("");
    setUsername("");
    setLoginPassword("");
    setLoginError("");
    setFile(null);
    setPreview("");
    setResult(null);
    setHistory([]);
    setError("");
    setPage("dashboard");
    if (inputRef.current) inputRef.current.value = "";
  }

  async function runInspection() {
    if (!file || loading) return;

    setLoading(true);
    setError("");

    try {
      const formData = new FormData();
      formData.append("file", file);

      const response = await fetch(`${API_URL}/inspect`, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${token}`,
        },
        body: formData,
      });

      if (response.status === 401) {
        handleLogout();
        setLoginError("Your session has expired. Please log in again.");
        return;
      }

      const data = await parseJsonSafe(response);
      if (!response.ok) {
        throw new Error(
          data?.detail || `Inspection failed with status ${response.status}.`
        );
      }

      if (!data?.overall || !data?.models) {
        throw new Error("Backend returned an unexpected combined inspection response.");
      }

      const record = {
        ...data,
        previewUrl: preview,
        time: new Date().toLocaleTimeString([], {
          hour: "2-digit",
          minute: "2-digit",
          second: "2-digit",
        }),
      };

      setResult(record);
      setHistory((prev) => [record, ...prev].slice(0, 6));
      setHealth((prev) => ({ ...prev, status: "healthy" }));
    } catch (err) {
      setError(
        friendlyNetworkError(
          err,
          "Unable to complete inspection. Check whether the backend is running."
        )
      );
    } finally {
      setLoading(false);
    }
  }

  function loadHistoryItem(item) {
    setResult(item);
    setPreview(item.previewUrl || "");
    setError("");
  }

  if (!token) {
    return (
      <div className="login-screen">
        <div className="login-card">
          <div className="login-brand-icon">
            <ScanSearch size={30} />
          </div>
          <div className="login-brand-name">
            VisionInspect<span>AI</span>
          </div>
          <div className="login-subtitle">MANUFACTURING QUALITY INSPECTION</div>
          <div className="login-divider" />

          <h1>Operator Login</h1>
          <p className="login-description">
            Sign in to run combined Autoencoder, PatchCore, and experimental
            U-Net inspections.
          </p>

          <form onSubmit={handleLogin}>
            <label className="login-label" htmlFor="login-username">
              USERNAME
            </label>
            <input
              id="login-username"
              className="login-input"
              type="text"
              placeholder="Enter username"
              value={loginUsername}
              onChange={(e) => setLoginUsername(e.target.value)}
              autoComplete="username"
              required
            />

            <label className="login-label" htmlFor="login-password">
              PASSWORD
            </label>
            <input
              id="login-password"
              className="login-input"
              type="password"
              placeholder="Enter password"
              value={loginPassword}
              onChange={(e) => setLoginPassword(e.target.value)}
              autoComplete="current-password"
              required
            />

            {loginError && (
              <div className="login-error" role="alert">
                <AlertCircle size={16} />
                <span>{loginError}</span>
              </div>
            )}

            <button
              className="login-button"
              type="submit"
              disabled={loginLoading}
            >
              {loginLoading ? (
                <>
                  <LoaderCircle size={17} className="spin" />
                  Signing in...
                </>
              ) : (
                <>
                  <LockKeyhole size={16} />
                  Sign In
                  <ArrowRight size={15} />
                </>
              )}
            </button>
          </form>

          <div className="login-security">
            <ShieldCheck size={14} />
            <span>
              API:{" "}
              <strong className={health.status === "offline" ? "text-err" : "text-ok"}>
                {health.status === "healthy"
                  ? "Connected"
                  : health.status === "offline"
                    ? "Offline"
                    : "Checking..."}
              </strong>
            </span>
          </div>
        </div>
        <div className="login-footer">
          VISIONINSPECT-AI · MVTEC AD BOTTLE INSPECTION
        </div>
      </div>
    );
  }

  const overall = result?.overall;
  const overallPred = overall?.prediction || null;
  const overallClass = loading
    ? "loading"
    : overallPred === "defective"
      ? "defective"
      : overallPred === "normal"
        ? "normal"
        : overallPred === "incomplete"
          ? "incomplete"
          : "idle";

  return (
    <div className={`app-shell ${page === "dashboard" ? "one-screen" : ""}`}>
      <header className="top-nav">
        <div className="nav-brand" onClick={() => setPage("dashboard")} role="button" tabIndex={0}>
          <div className="brand-icon">
            <ScanSearch size={20} />
          </div>
          <div>
            <span className="brand-title">
              VisionInspect<span>AI</span>
            </span>
            <span className="brand-sub">QUALITY INSPECTION · BOTTLE</span>
          </div>
        </div>

        <nav className="nav-links" aria-label="Main navigation">
          <button
            type="button"
            className={`nav-tab ${page === "dashboard" ? "active" : ""}`}
            onClick={() => setPage("dashboard")}
          >
            <LayoutDashboard size={15} />
            Dashboard
          </button>
          <button
            type="button"
            className={`nav-tab ${page === "about" ? "active" : ""}`}
            onClick={() => setPage("about")}
          >
            <Info size={15} />
            About
          </button>
        </nav>

        <div className="nav-right">
          <div
            className={`api-pill ${health.status === "healthy" ? "ok" : health.status === "offline" ? "err" : "warn"}`}
            title={`Backend status: ${health.status}`}
          >
            <span className="status-dot" />
            <span>
              {health.status === "healthy"
                ? `Online · ${(health.device || "cpu").toUpperCase()}`
                : health.status === "offline"
                  ? "API Offline"
                  : health.status === "degraded"
                    ? "Degraded"
                    : "Connecting"}
            </span>
          </div>

          <div className="user-pill">
            <Cpu size={13} />
            <span>{username || "operator"}</span>
          </div>

          <button type="button" className="btn-logout" onClick={handleLogout}>
            <LogOut size={14} />
            <span>Logout</span>
          </button>
        </div>
      </header>

      {page === "about" ? (
        <main className="about-container">
          <AboutPage onBack={() => setPage("dashboard")} />
        </main>
      ) : (
        <main className="dashboard-grid">
          {/* LEFT COLUMN: COMPACT UPLOAD & HISTORY */}
          <aside className="control-panel">
            <div className="panel-title">
              <Upload size={15} />
              <span>Product Image</span>
              <span className="category-chip">MVTec Bottle</span>
            </div>

            <input
              ref={inputRef}
              type="file"
              accept="image/jpeg,image/png,image/webp,image/bmp,image/tiff"
              hidden
              onChange={handleFileChange}
            />

            <div
              className={`upload-zone ${preview ? "has-image" : ""}`}
              onClick={() => inputRef.current?.click()}
              onDragOver={(e) => e.preventDefault()}
              onDrop={handleDrop}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") inputRef.current?.click();
              }}
            >
              {preview ? (
                <img src={preview} alt="Uploaded bottle" className="preview-image" />
              ) : (
                <>
                  <div className="upload-icon">
                    <Upload size={22} />
                  </div>
                  <strong>Drop image or click to browse</strong>
                  <span>PNG, JPG, WEBP, BMP, TIFF (max 15 MB)</span>
                </>
              )}
            </div>

            {file && (
              <div className="file-chip">
                <FileImage size={15} />
                <div className="file-chip-text">
                  <strong title={file.name}>{file.name}</strong>
                  <span>
                    {formatFileSize(file.size)}
                    {result?.original_width
                      ? ` · ${result.original_width}×${result.original_height}`
                      : ""}
                  </span>
                </div>
                <button
                  type="button"
                  className="icon-btn"
                  onClick={removeFile}
                  aria-label="Remove image"
                >
                  <Trash2 size={14} />
                </button>
              </div>
            )}

            <button
              type="button"
              className="btn-inspect"
              onClick={runInspection}
              disabled={!file || loading}
            >
              {loading ? (
                <>
                  <LoaderCircle size={16} className="spin" />
                  Inspecting (3 Models)...
                </>
              ) : (
                <>
                  <ScanSearch size={16} />
                  Inspect Image
                  <ArrowRight size={15} />
                </>
              )}
            </button>

            <p className="run-hint">
              Runs <strong>Autoencoder</strong>, <strong>PatchCore</strong>, and{" "}
              <strong>U-Net</strong> automatically in one pass.
            </p>

            {error && (
              <div className="inline-error" role="alert">
                <AlertCircle size={15} />
                <span>{error}</span>
              </div>
            )}

            <div className="history-box">
              <div className="history-box-head">
                <Database size={13} />
                <span>Session History</span>
                <span className="hist-count">{history.length}</span>
              </div>
              {history.length === 0 ? (
                <div className="history-empty">No inspections yet.</div>
              ) : (
                <div className="history-list">
                  {history.map((item, idx) => (
                    <button
                      key={`${item.filename}-${item.time}-${idx}`}
                      type="button"
                      className={`history-item ${result === item ? "selected" : ""}`}
                      onClick={() => loadHistoryItem(item)}
                    >
                      <span className="hist-name" title={item.filename}>
                        {item.filename}
                      </span>
                      <span
                        className={`hist-pill ${item.overall?.prediction || "incomplete"}`}
                      >
                        {(item.overall?.prediction || "incomplete").toUpperCase()}
                      </span>
                    </button>
                  ))}
                </div>
              )}
            </div>
          </aside>

          {/* RIGHT COLUMN: OVERALL VERDICT + 3 MODEL CARDS */}
          <section className="results-area">
            <div className={`overall-banner ${overallClass}`}>
              <div className="overall-left">
                <div className="overall-icon">
                  {loading ? (
                    <LoaderCircle size={26} className="spin" />
                  ) : overallPred === "defective" ? (
                    <AlertCircle size={26} />
                  ) : overallPred === "normal" ? (
                    <CheckCircle2 size={26} />
                  ) : overallPred === "incomplete" ? (
                    <AlertTriangle size={26} />
                  ) : (
                    <Activity size={26} />
                  )}
                </div>
                <div>
                  <span className="overall-kicker">OVERALL INSPECTION RESULT</span>
                  <div className="overall-verdict-row">
                    <h2>
                      {loading
                        ? "RUNNING INSPECTION..."
                        : overallPred
                          ? overallPred.toUpperCase()
                          : "AWAITING IMAGE"}
                    </h2>
                    {overall?.disagreement && !loading && (
                      <span className="alert-tag warn">
                        <AlertTriangle size={12} />
                        {overall.agreement === "disagreement"
                          ? "MODELS DISAGREE"
                          : "EXP. U-NET DIVERGES"}
                      </span>
                    )}
                    {overall && !overall.complete && !loading && (
                      <span className="alert-tag err">
                        <AlertCircle size={12} />
                        INCOMPLETE ({overall.models_failed.join(", ")})
                      </span>
                    )}
                  </div>
                  <p className="overall-sub">
                    {loading
                      ? "Executing Autoencoder, PatchCore, and experimental U-Net sequentially on CPU."
                      : overall?.disagreement_summary
                        ? overall.disagreement_summary
                        : overall
                          ? `Rule: OR consensus on Autoencoder + PatchCore (U-Net is experimental). Completed in ${formatDuration(result.execution_time_ms)}.`
                          : "Upload a bottle image and click Inspect Image to evaluate all three models together."}
                  </p>
                </div>
              </div>

              <div className="overall-votes">
                <div className="vote-chip">
                  <span>AE</span>
                  <strong className={overall?.votes?.autoencoder || "idle"}>
                    {loading
                      ? "..."
                      : overall?.votes?.autoencoder
                        ? overall.votes.autoencoder.toUpperCase()
                        : result?.models?.autoencoder?.status === "error"
                          ? "ERR"
                          : "—"}
                  </strong>
                </div>
                <div className="vote-chip">
                  <span>PatchCore</span>
                  <strong className={overall?.votes?.patchcore || "idle"}>
                    {loading
                      ? "..."
                      : overall?.votes?.patchcore
                        ? overall.votes.patchcore.toUpperCase()
                        : result?.models?.patchcore?.status === "error"
                          ? "ERR"
                          : "—"}
                  </strong>
                </div>
                <div className="vote-chip exp">
                  <span>U-Net*</span>
                  <strong className={overall?.votes?.unet_experimental || "idle"}>
                    {loading
                      ? "..."
                      : overall?.votes?.unet_experimental
                        ? overall.votes.unet_experimental.toUpperCase()
                        : result?.models?.unet?.status === "error"
                          ? "ERR"
                          : "—"}
                  </strong>
                </div>
              </div>
            </div>

            <div className="models-grid">
              <AutoencoderCard data={result?.models?.autoencoder} loading={loading} />
              <PatchCoreCard data={result?.models?.patchcore} loading={loading} />
              <UNetCard data={result?.models?.unet} loading={loading} />
            </div>

            <div className="legend-bar">
              <div className="legend-scale">
                <span>LOW</span>
                <div className="gradient-bar" />
                <span>HIGH ANOMALY / PROB</span>
              </div>
              <div className="legend-note">
                Scores are model-specific (not calibrated confidence %).{" "}
                <button
                  type="button"
                  className="inline-link"
                  onClick={() => setPage("about")}
                >
                  Combination rule &amp; methodology
                </button>
              </div>
            </div>
          </section>
        </main>
      )}
    </div>
  );
}

export default App;
