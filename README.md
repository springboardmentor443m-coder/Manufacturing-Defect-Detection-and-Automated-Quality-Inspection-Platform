# VisionInspect AI

### Manufacturing Defect Detection and Automated Quality Inspection Platform

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11" />
  <img src="https://img.shields.io/badge/FastAPI-0.115.6-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI 0.115.6" />
  <img src="https://img.shields.io/badge/React-18.3-61DAFB?style=for-the-badge&logo=react&logoColor=0F172A" alt="React 18.3" />
  <img src="https://img.shields.io/badge/TypeScript-5.6-3178C6?style=for-the-badge&logo=typescript&logoColor=white" alt="TypeScript 5.6" />
  <img src="https://img.shields.io/badge/PyTorch-2.13-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch 2.13" />
  <img src="https://img.shields.io/badge/PostgreSQL-16-4169E1?style=for-the-badge&logo=postgresql&logoColor=white" alt="PostgreSQL 16" />
  <img src="https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker Compose" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="MIT License" />
</p>

**VisionInspect AI** is an end-to-end automated visual quality inspection platform for discrete manufacturing lines. It integrates **PatchCore** unsupervised anomaly detection, category-isolated **ResNet18 U-Net** supervised defect segmentation, an OpenCV geometry and visual-overlay pipeline, a fail-safe deterministic **Quality Control (QC) Decision Engine**, **PostgreSQL + Alembic** audit persistence, **Argon2id + HttpOnly session authentication**, and a **React + TypeScript** inspection workstation inside a reproducible **Docker Compose** stack.

---

## Table of Contents

- [Introduction](#introduction)
- [Key Features](#key-features)
- [Quick Start — Local Installation](#quick-start--local-installation)
- [System Architecture](#system-architecture)
- [Application Workflow](#application-workflow)
- [AI/ML Models](#aiml-models)
  - [PatchCore — Anomaly Detection](#patchcore--anomaly-detection)
  - [U-Net — Pixel-Level Defect Segmentation](#u-net--pixel-level-defect-segmentation)
  - [Dual Inspection Mode](#dual-inspection-mode)
- [Dataset and Experimental Protocol](#dataset-and-experimental-protocol)
- [Model Evaluation and Performance Metrics](#model-evaluation-and-performance-metrics)
- [Image Processing and Visualization](#image-processing-and-visualization)
- [Backend API Documentation](#backend-api-documentation)
- [Frontend Application](#frontend-application)
- [Database and Persistence](#database-and-persistence)
- [Authentication and Security](#authentication-and-security)
- [Quality Control Decision Engine](#quality-control-decision-engine)
- [Docker and Deployment Architecture](#docker-and-deployment-architecture)
- [Testing and Verification](#testing-and-verification)
- [Project Structure](#project-structure)
- [Limitations and Future Scope](#limitations-and-future-scope)
- [Contributing Guidelines — Interns / Collaborators](#contributing-guidelines--interns--collaborators)
- [Requirements and Technology Stack](#requirements-and-technology-stack)

---

## Introduction

Manual visual inspection on high-throughput manufacturing lines suffers from operator fatigue, subjective pass/fail criteria across shifts, inconsistent lighting interpretation, and limited traceability when defective parts escape downstream. Conversely, standalone machine learning notebooks produce raw tensors or anomaly scores without input validation, threshold governance, concurrency control, audit logs, or operator workflows.

**VisionInspect AI** bridges that gap by combining two complementary computer vision paradigms inside a structured software platform:

- **Unsupervised Anomaly Detection (PatchCore):** Learns nominal appearance strictly from defect-free reference samples using frozen ResNet18 multi-scale embeddings, detecting unexpected structural or surface deviations without requiring pixel annotations for every conceivable failure mode.
- **Supervised Defect Segmentation (ResNet18 U-Net):** Predicts calibrated pixel-level probability maps and binary defect masks trained on annotated defect categories (`bottle`, `metal_nut`, `tile`), enabling quantitative component counts, defect area ratios, and bounding boxes.

Unlike a standalone inference script, VisionInspect AI separates **ML calibration**, **post-processing visualization**, **QC policy adjudication**, **database/artifact persistence**, and **user authentication**:

| Aspect | Current Verified Capability | Future Scope (Not Yet Implemented) |
|---|---|---|
| **Categories** | `bottle`, `metal_nut`, `tile` (MVTec AD) | Additional product lines & defect taxonomies |
| **QC Policy** | Fail-safe deterministic engine defaulting to `UNDECIDED` (`POLICY_UNCONFIGURED`) | Organization-supplied tolerances enabling `PASS`/`REWORK`/`REJECT` sign-off |
| **Authentication** | Self-service `inspector` registration, Argon2id, HttpOnly sessions, CSRF, RBAC guard hooks | Admin user-management UI, SMTP email password recovery |
| **Deployment** | Local Docker Compose verification environment (`visioninspect-5g-verify`) | Cloud/cluster orchestration, distributed queues, external object storage |

---

## Key Features

- **Dual-Paradigm Visual Inspection:** Supports `patchcore`, `unet`, and `dual` execution modes with strict category isolation (`bottle`, `metal_nut`, `tile`) and SHA-256 artifact verification on startup via `ModelRegistry`.
- **Unbounded Distance & Calibrated Probability Separation:** Preserves PatchCore's raw Euclidean k-NN anomaly distance alongside U-Net's calibrated sigmoid probabilities without averaging scores or fusing masks.
- **Diagnostic Visual Evidence Bundle:** Generates and stores up to six PNG artifacts per inspection (`original_image`, `patchcore_heatmap`, `unet_probability_map`, `unet_binary_mask`, `unet_bbox_overlay`, `composite_visualization`) with SHA-256 header verification (`X-Artifact-SHA256`).
- **Deterministic Fail-Safe QC Decision Engine:** Evaluates PatchCore evidence, U-Net geometry, and 6 explicit `ModelAgreementState` classifications; fails closed to `UNDECIDED` whenever required organizational policies are unconfigured or a model is unavailable.
- **Bounded Concurrency & Timeout Hardening:** Uses `InferenceWorkerManager` (`MAX_CONCURRENT_INFERENCES`) so timed-out HTTP requests (`504`) never release semaphore permits early before the underlying PyTorch thread finishes.
- **PostgreSQL 16 + Alembic Persistence:** Asynchronous SQLAlchemy 2.0 ORM with `AsyncUnitOfWork` and focused repositories tracking `users`, `user_sessions`, `inspections`, `model_executions`, `qc_decisions`, and `artifact_metadata`, paired with `LocalFileArtifactStore`.
- **Authenticated React + TypeScript Operator UI:** Opens on a Welcome/Sign In gate (`/login`) with self-service inspector registration (`/register`), protected inspection routes, analytics dashboard, UUID inspection lookup, and interactive artifact viewer.
- **Dockerized Local Infrastructure:** Multi-container setup (`postgres`, `migrate`, `backend`, `frontend`) with healthchecks, non-root runtime containers, and persistent named volumes.

---

## Quick Start — Local Installation

### 1. Prerequisites

- **Docker Desktop** (Engine + Docker Compose v2) running locally with sufficient disk space for backend/frontend images
- **Git**
- **MVTec AD authorized checkpoints and assets** already present in `artifacts/models/` (protected SHA-256 manifests)
- **Authorized ResNet18 Torch Hub checkpoint (`resnet18-f37072fd.pth`):** Models never download weights silently at runtime. `PatchCoreFeatureExtractor` loads `resnet18-f37072fd.pth` from `Path(torch.hub.get_dir()) / "checkpoints"` (which inside the container resolves to `/app/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth` via `USER visioninspect`'s `/app` home directory). Ensure `resnet18-f37072fd.pth` is present on the host under `${HOME}/.cache/torch/hub/checkpoints` (or set `TORCH_HUB_CHECKPOINTS_DIR` in `.env`) so Compose mounts it read-only into `/app/.cache/torch/hub/checkpoints`. (U-Net inference loads self-contained `unet_<category>.pt` checkpoints and only requires `resnet18-f37072fd.pth` during training initialization.)

### 2. Clone the Repository

```bash
git clone https://github.com/springboardmentor443m-coder/Manufacturing-Defect-Detection-and-Automated-Quality-Inspection-Platform.git
cd Manufacturing-Defect-Detection-and-Automated-Quality-Inspection-Platform
```

*(If collaborating as an intern, check out your personal branch before making edits — see [Contributing Guidelines](#contributing-guidelines--interns--collaborators).)*

### 3. Configure Environment Variables

Create your local `.env` from the template without committing or printing secrets:

```bash
cp .env.example .env
```

On Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Review `.env` locally and set:
- A strong `POSTGRES_PASSWORD` (and matching `DATABASE_URL` if running local host commands)
- Host port and URL overrides if using non-default ports: `.env.example` defaults to `5432` (PostgreSQL), `8000` (Backend), and `5173` (Frontend). In the isolated `visioninspect-5g-verify` environment documented below, `.env` sets `POSTGRES_PORT=55432`, `BACKEND_PORT=18000`, `FRONTEND_PORT=15173`, `VITE_API_BASE_URL=http://localhost:18000`, and `CORS_ALLOW_ORIGINS=["http://localhost:15173","http://127.0.0.1:15173"]` to avoid colliding with other local services
- `TORCH_HUB_CHECKPOINTS_DIR` pointing to the host folder containing `resnet18-f37072fd.pth`
- `AUTH_COOKIE_SECURE=false` for local `http://localhost` development (`true` is enforced automatically when `APP_ENV=production` or `staging`)

### 4. Start Docker Desktop & Launch Services

Ensure Docker Desktop is running, then build and start the stack under the isolated verification project name:

```bash
docker compose -p visioninspect-5g-verify up -d --wait
```

Docker Compose automatically starts `postgres`, runs one-shot `migrate` (`alembic upgrade head`), waits for readiness, and brings up `backend` and `frontend`.

### 5. Verify Service Health

```bash
docker compose -p visioninspect-5g-verify ps -a
```

Check backend liveness, readiness (PostgreSQL connectivity + verified model registry), and frontend Nginx health:

```bash
curl -fsS http://localhost:18000/health
curl -fsS http://localhost:18000/ready
curl -fsS http://localhost:15173/healthz
```

Expected `/health` and `/ready` JSON status values are `"ok"` and `"ready"`.

### 6. Access the Application

| Service | Verified Local URL | Notes |
|---|---|---|
| **Frontend Web UI** | http://localhost:15173 | Opens at `/login`; create an `inspector` account at `/register` |
| **Backend REST API** | http://localhost:18000 | Requires authenticated session cookie for `/inspections/*` and `/analytics/*` |
| **Swagger / OpenAPI Docs** | http://localhost:18000/docs | Interactive FastAPI OpenAPI schema |
| **PostgreSQL 16 (Localhost Bind)** | `127.0.0.1:55432` | Bound to loopback only; port configured via `POSTGRES_PORT` (`5432` default in Compose) |

---

## System Architecture

```mermaid
flowchart TB
    User["Operator / QA Browser"] -->|"HTTP :15173"| Nginx["Frontend Container (Nginx + React 18 SPA)"]
    Nginx -->|"CORS + HttpOnly Cookies + X-CSRF-Token :18000"| API["FastAPI Backend (src.api.main:app)"]

    subgraph Backend["FastAPI Application Layer (src/api)"]
        MW["RequestCorrelationMiddleware (X-Request-ID)"]
        Auth["AuthService & Dependencies (Argon2id, Session Cookie, CSRF, RateLimiter)"]
        InspSvc["InspectionApplicationService"]
        Workers["InferenceWorkerManager (Bounded Permits + Shutdown Drain)"]
        API --> MW --> Auth
        Auth --> InspSvc --> Workers
    end

    subgraph ML["Verified ML & Quality Layer"]
        Reg["ModelRegistry (SHA-256 + Protocol B Metadata)"]
        Disp["InferenceDispatcher (patchcore / unet / dual)"]
        PC["PatchCore Pipeline (ResNet18 L2+L3 + Greedy Coreset + k-NN)"]
        UN["ResNet18UNet Pipeline (Encoder-Decoder + Calibrated Mask)"]
        Post["DefectPostProcessor & InspectionVisualizer (OpenCV)"]
        QC["QCDecisionEngine (Fail-Safe Precedence Rules)"]
        Workers --> Disp
        Reg --> Disp
        Disp --> PC
        Disp --> UN
        PC --> Post
        UN --> Post
        Post --> QC
    end

    subgraph Storage["Persistence Layer"]
        UoW["AsyncUnitOfWork + Repositories (SQLAlchemy 2.0)"]
        PG[("PostgreSQL 16 (postgres_data Volume)")]
        FS[("LocalFileArtifactStore (inspection_artifacts Volume)")]
        InspSvc --> UoW --> PG
        InspSvc --> FS
        Auth --> UoW
    end
```

### Major Component Responsibilities

- **Frontend (`frontend/`):** React 18 + TypeScript SPA compiled with Vite and served by unprivileged Nginx (`1.27-alpine`). Handles session restoration (`/auth/me`), login/registration gates, image upload validation, and inspection/overlay rendering via `ApiClient` with `credentials: "include"` and `X-CSRF-Token` injection.
- **FastAPI Layer (`src/api/`):** Zero-side-effect `create_app()` factory ([app.py](src/api/app.py)), explicit lifecycle container `AppContainer` ([lifespan.py](src/api/lifespan.py)), `RequestCorrelationMiddleware` ([middleware.py](src/api/middleware.py)), structured error mapping ([exceptions.py](src/api/exceptions.py)), and `InferenceWorkerManager` ([worker_manager.py](src/api/worker_manager.py)).
- **Authentication Layer (`src/api/auth_security.py`, `src/api/services/auth_service.py`):** Manages Argon2id hashing, opaque 256-bit DB-hashed session tokens, CSRF tokens, and per-IP/per-account sliding-window rate limits.
- **Model Registry & Dispatcher (`src/inference/`):** `ModelRegistry` validates category YAML manifests (`bottle`, `metal_nut`, `tile`) and SHA-256 checksums before execution; `InferenceDispatcher` runs shared `256x256` preprocessing and executes requested runner(s) sequentially within a single concurrency permit.
- **Post-Processing & Visualizer (`src/postprocessing/`):** Extracts connected components, areas, bounding boxes, and centroids strictly from calibrated U-Net binary masks and encodes separate PNG overlays (`InspectionVisualizer`).
- **QC Decision Engine (`src/quality/`):** Stateless rule engine ([decision_engine.py](src/quality/decision_engine.py)) converting Phase 5B outputs via `evidence_from_phase5b` into auditable `QCDecisionResult` objects (`PASS`, `REVIEW`, `REWORK`, `REJECT`, or `UNDECIDED`).
- **Database & Storage (`src/database/`, `src/storage/`):** `AsyncUnitOfWork` coordinates atomic database transactions across repositories without storing raw image bytes in SQL; `LocalFileArtifactStore` writes UUID-scoped PNG artifacts atomically with SHA-256 integrity checks.

---

## Application Workflow

```mermaid
sequenceDiagram
    actor Operator
    participant UI as React Frontend (:15173)
    participant API as FastAPI Backend (:18000)
    participant Worker as InferenceWorkerManager & Dispatcher
    participant QC as QCDecisionEngine
    participant DB as PostgreSQL 16
    participant Store as LocalFileArtifactStore

    Operator->>UI: Open http://localhost:15173 (redirects to /login)
    Operator->>UI: Register or Sign In
    UI->>API: POST /auth/login (email, password, remember_me)
    API->>DB: Verify Argon2id hash & create user_sessions row
    API-->>UI: 200 OK + HttpOnly vi_session cookie + vi_csrf + csrf_token
    Operator->>UI: Select category, mode, and PNG/JPEG image -> Submit
    UI->>API: POST /inspections (multipart FormData + X-CSRF-Token)
    API->>Store: Persist sanitized original_image PNG + compute SHA-256
    API->>Worker: Acquire bounded permit & preprocess 256x256 RGB tensor
    Worker->>Worker: Execute PatchCore and/or ResNet18UNet cleanly
    Worker-->>API: DispatchResult (separate model scores & masks)
    API->>API: DefectPostProcessor geometry + InspectionVisualizer PNGs
    API->>QC: Evaluate InspectionEvidence against configs/quality/<category>.yaml
    QC-->>API: QCDecisionResult (e.g., UNDECIDED when policy_configured=false)
    API->>Store: Atomic write visual PNG artifacts
    API->>DB: AsyncUnitOfWork commit (inspection, executions, decision, artifacts)
    API-->>UI: 201 Created (InspectionResponse)
    UI->>API: GET /inspections/{id}/overlay?artifact_type=...
    API->>Store: Verify SHA-256 digest & stream PNG bytes
    API-->>UI: 200 OK (image/png + X-Artifact-SHA256)
```

### Status & Decision Concepts (Strictly Distinct)

A common pitfall in automated inspection systems is conflating runtime execution health, ML detection output, cross-model agreement, and final manufacturing disposition. VisionInspect AI keeps these four axes explicitly separated:

| Concept | Enum / Possible Values | What It Represents |
|---|---|---|
| **Inspection Lifecycle Status** | `PENDING`, `PROCESSING`, `COMPLETED`, `PARTIAL_FAILURE`, `FAILED` | Operational execution status of the pipeline (e.g., `COMPLETED` means models, post-processing, QC evaluation, and storage all finished without runtime failure). |
| **Model Detection Output** | PatchCore `is_anomaly` (`true`/`false` from k-NN distance >= threshold); U-Net `has_defect_pixels` (`true`/`false` from calibrated binary mask) | Individual model observations in separate mathematical score spaces. |
| **Model Agreement (`ModelAgreementState`)** | `BOTH_DETECTED`, `PATCHCORE_ONLY_ANOMALY`, `UNET_ONLY_DEFECT`, `NEITHER_DETECTED`, `PARTIAL_MODEL_UNAVAILABLE`, `NO_MODELS_AVAILABLE` | Explicit comparison between PatchCore and U-Net findings; model disagreement remains visible in audit records. |
| **Final QC Disposition (`QCDisposition`)** | `PASS`, `REVIEW`, `REWORK`, `REJECT`, `UNDECIDED` | Organizational quality outcome produced by `QCDecisionEngine`. `COMPLETED` + `BOTH_DETECTED` still yields `UNDECIDED` (`QCOperationalStatus.POLICY_UNCONFIGURED`) when acceptance tolerances have not been supplied. |

---

## AI/ML Models

```mermaid
flowchart LR
    Input["Uploaded Image (RGB, 16..4096px)"] --> Prep["ImagePreprocessor: Resize 256x256 Bilinear + ImageNet Normalize"]
    Prep --> Mode{"Dispatch Mode"}

    Mode -->|"patchcore or dual"| PC1["Frozen ResNet18 Backbone"]
    PC1 --> PC2["Layer2 (128x32x32) + Upsampled Layer3 (256x32x32)"]
    PC2 --> PC3["Concatenated Patches (1024 x 384)"]
    PC3 --> PC4["Chunked Euclidean k-NN vs Greedy K-Center Coreset Bank"]
    PC4 --> PC5["Max Patch Distance Score + Upsampled 256x256 Anomaly Map"]
    PC5 --> PC6["Threshold Comparison (distance >= calibrated_threshold)"]

    Mode -->|"unet or dual"| UN1["Category-Isolated ResNet18UNet"]
    UN1 --> UN2["5-Stage Encoder + Bilinear Decoder + Skip Connections"]
    UN2 --> UN3["Raw Logits (1x256x256) -> Sigmoid Probability Map"]
    UN3 --> UN4["Category Calibrated Threshold -> Binary Mask {0, 1}"]
    UN4 --> UN5["OpenCV 8-Connected Components + BBoxes + Centroids"]

    PC6 --> QC["Evidence Adapter (No Score Averaging)"]
    UN5 --> QC
```

### PatchCore — Anomaly Detection

Implemented across [src/models/patchcore/](src/models/patchcore/) and [patchcore_runner.py](src/inference/patchcore_runner.py):

- **Industrial Rationale:** Learns only from normal (`good`) reference parts, detecting novel defect appearances without requiring labeled defective masks for every anomaly type.
- **Multi-Scale Feature Extraction (`PatchCoreFeatureExtractor`):** Passes standardized `(B, 3, 256, 256)` tensors through a frozen ImageNet-pretrained **ResNet18** backbone (`requires_grad=False`, `eval()`). Extracts `layer2` `(B, 128, 32, 32)` and `layer3` `(B, 256, 16, 16)`, bilinearly upsamples `layer3` to `(32, 32)`, and concatenates along channels to form `384`-dimensional descriptors across a `32x32` spatial grid (`1,024` patch vectors per image).
- **Coreset Subsampling (`GreedyKCenterSampler`):** Applies iterative minimax facility-location (Greedy k-Center) subsampling to nominal training patch embeddings (`PatchMemoryBank`), keeping inference memory bounded while preserving boundary coverage.
- **Chunked k-NN Scoring & Heatmap (`PatchCoreScorer`):** Evaluates nearest-neighbor Euclidean distances between query patches and the category-isolated coreset memory bank in chunks (`DEFAULT_CHUNK_SIZE = 256`). Spatial `(32, 32)` patch distances are bilinearly interpolated to `(256, 256)` for visualization (`anomaly_map`), and image-level scoring uses `max` patch distance (`scoring_strategy="max"`).
- **Important Score Semantics:** PatchCore image scores and anomaly maps represent **unbounded Euclidean k-NN feature distances**, **not** pixel probabilities or calibrated percentages. Anomaly classification compares raw image distance against each category's Protocol B validation-calibrated threshold (`bottle: 3.8991`, `metal_nut: 4.9338`, `tile: 4.8229`).

### U-Net — Pixel-Level Defect Segmentation

Implemented across [src/models/unet/](src/models/unet/) and [unet_runner.py](src/inference/unet_runner.py):

- **Category-Isolated Architecture (`ResNet18UNet`):** Each product category owns an independent encoder-decoder instance with zero parameter sharing across categories or with PatchCore:
  - **Encoder (ResNet18 stages):** `enc0` `(64, 128, 128)`, `enc1` `(64, 64, 64)`, `enc2` `(128, 32, 32)`, `enc3` `(256, 16, 16)`, `enc4` bottleneck `(512, 8, 8)`.
  - **Bilinear Skip-Connection Decoder (`[256, 128, 64, 64, 32]`):** Progressively upsamples (`mode="bilinear"`, `align_corners=False`), concatenates aligned encoder skip maps, applies double `3x3 Conv -> BatchNorm2d -> ReLU` blocks (`ConvBlock`), and outputs raw logits `(B, 1, 256, 256)` via a `1x1` convolution head.
- **Probability Map vs. Calibrated Binary Mask:** Applying `torch.sigmoid(logits)` yields a continuous per-pixel defect probability map in `[0, 1]`. During inference (`UNetInferencePipeline`), pixels strictly above the frozen category validation threshold (`bottle: 0.60`, `metal_nut: 0.55`, `tile: 0.75`) become the calibrated binary segmentation mask `{0, 1}`.
- **Geometry Extraction (`DefectPostProcessor`):** Runs OpenCV 8-connected component analysis on the untouched calibrated mask to compute defect component count, total defect pixels, percentage of processed area, per-component bounding boxes `[x, y, w, h]`, and centroids `(cx, cy)`.

### Dual Inspection Mode

When `model_mode="dual"` is selected in `InferenceDispatcher`:

1. Both runners share the single validated `PreparedInferenceInput` (`256x256` RGB tensor) and execute **sequentially** inside one `InferenceWorkerManager` permit (keeping CPU/memory predictable and never exceeding `MAX_CONCURRENT_INFERENCES`).
2. Outputs are returned as independent `ModelExecutionORM` records (`patchcore` and `unet`) with distinct `score_space` identifiers (`unbounded_euclidean_knn_distance` vs. `sigmoid_pixel_probability`).
3. **Why scores are not averaged:** Distance metrics in `(0, +inf)` and probabilities in `[0, 1]` are mathematically incommensurable. Instead, `QCDecisionEngine` surfaces `ModelAgreementState` alongside visual overlays to assist human inspection review. Dual execution **never** automatically approves or rejects a part unless an organizational QC policy is explicitly configured.

---

## Dataset and Experimental Protocol

VisionInspect AI is built around three industrial inspection categories from the **MVTec Anomaly Detection (MVTec AD)** dataset (`974` total images, `100%` 1:1 mask parity across all `240` defective samples verified in [actual_data_readiness.md](docs/data_pipeline/actual_data_readiness.md)):

- **`bottle`** (`900x900` native RGB; defects: `broken_large`, `broken_small`, `contamination`)
- **`metal_nut`** (`700x700` native RGB; defects: `bent`, `color`, `flip`, `scratch`)
- **`tile`** (`840x840` native RGB; defects: `crack`, `glue_strip`, `gray_stroke`, `oil`, `rough`)

### Comparative Evaluation Protocol (`Protocol B`)

To enable an apples-to-apples, leakage-free benchmark between unsupervised PatchCore and supervised ResNet18 U-Net, [src/dataset/splits.py](src/dataset/splits.py) defines deterministic splitting (`seed=42`, `stratify_by_subtype=True`, verified disjoint via `SplitResult.verify_no_leakage()`):

| Split | Images | Role in Platform |
|---|---:|---|
| **Train** | 681 | Fits category U-Net weights and Protocol-B-isolated PatchCore normal memory banks (`160` bottle, `169` metal_nut, `184` tile normal samples) |
| **Validation** | 144 | Calibrates U-Net per-category pixel thresholds (`0.60`/`0.55`/`0.75`) and PatchCore nominal-only quantile thresholds |
| **Test** | 149 | Reserved strictly for the frozen final benchmark (`112` normal, `37` defective across `bottle` 45, `metal_nut` 52, `tile` 52 in `protocol_b_benchmark_summary.json`) |
| **Total** | **974** | Complete 3-category MVTec AD subset (`734` normal + `240` defective) |

**Leakage Prevention Design:** Protocol A (`527` train normal / `132` val normal / `315` test) places some nominal images in training that Protocol B allocates to held-out testing (`22` bottle, `29` metal_nut, `31` tile — see [protocol_b_evaluation_protocol.md](docs/data_pipeline/protocol_b_evaluation_protocol.md)). Therefore, all production runtime defaults (`PATCHCORE_PROTOCOL=protocol_b`) use isolated memory banks in `artifacts/models/patchcore_protocol_b/`, strictly separating train/validation from held-out test artifacts. Validation and test partitions are never mixed, and test images are never used for threshold tuning.

---

## Model Evaluation and Performance Metrics

All metrics below come directly from the frozen comparative benchmark reports ([protocol_b_comparative_benchmark.md](artifacts/reports/protocol_b_comparative/protocol_b_comparative_benchmark.md), [protocol_b_benchmark_summary.json](artifacts/reports/protocol_b_comparative/protocol_b_benchmark_summary.json), and [protocol_b_failure_analysis.md](artifacts/reports/protocol_b_comparative/protocol_b_failure_analysis.md)) evaluated on the `149`-image Protocol B test split (`112` normal, `37` defective).

> **Important Scope Note:** These numbers represent offline, frozen Protocol B benchmark evaluations on standardized `256x256` MVTec AD test images—they are **not** guarantees of live manufacturing line accuracy under unseen camera optics, lighting drift, or new defect distributions.

### PatchCore — Protocol B Test Benchmark (Macro Summary)

| Metric | Macro Result (3/3 Categories) |
|---|---:|
| Image AUROC | **0.9592** |
| Pixel AUROC | **0.9413** |
| Pixel AP | **0.5482** |
| AUPRO (`max_fpr=0.30`) | **0.8833** |
| Image Precision | **1.0000** |
| Image Recall | **0.6111** |
| Image F1 | **0.6952** |
| Normal FPR | **0.0000** |

### U-Net — Protocol B Test Benchmark (Macro Summary)

| Metric | Macro Result (3/3 Categories) |
|---|---:|
| Image AUROC (`max prob`) | **1.0000** |
| Pixel AUROC | **0.9586** |
| Pixel AP | **0.9430** |
| AUPRO (`max_fpr=0.30`) | **0.9427** |
| Micro Dice | **0.9347** |
| Micro IoU | **0.8794** |
| Precision | **0.9575** |
| Recall | **0.9137** |
| Defect Mean Dice | **0.9022** |
| Defect Mean IoU | **0.8286** |
| Normal False Positive Area | **0.0081%** |

### Per-Category Protocol B Comparison

| Category | Samples (N / Def) | PC Threshold (Euclidean) | PC Image AUROC | PC Image Precision / Recall / F1 | U-Net Threshold (Prob) | U-Net Micro Dice / IoU | U-Net Pixel AP / AUPRO | U-Net Normal FP Area % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`bottle`** | 45 (35 / 10) | 3.8991 | 1.0000 | 1.0000 / 1.0000 / 1.0000 | 0.60 | 0.8876 / 0.7979 | 0.8774 / 0.9246 | 0.0000% |
| **`metal_nut`** | 52 (37 / 15) | 4.9338 | 0.9964 | 1.0000 / 0.6667 / 0.8000 | 0.55 | 0.9747 / 0.9507 | 0.9819 / 0.9509 | 0.0009% |
| **`tile`** | 52 (40 / 12) | 4.8229 | 0.8812 | 1.0000 / 0.1667 / 0.2857 | 0.75 | 0.9417 / 0.8898 | 0.9697 / 0.9526 | 0.0233% |

### Metric Definitions

- **AUROC (Image / Pixel):** Area Under the ROC Curve measuring threshold-free ranking separability between anomalous and normal items (or defective and normal pixels).
- **Pixel AP:** Area under the pixel Precision-Recall curve, sensitive to class imbalance where defect pixels occupy a small fraction of total image area.
- **AUPRO (`max_fpr=0.30`):** Area Under the Per-Region Overlap curve up to 30% pixel false-positive rate, weighting each connected defect region equally regardless of size.
- **Precision & Recall:** Fraction of predicted positives that are true defects (`TP / (TP + FP)`) and fraction of ground-truth positives successfully detected (`TP / (TP + FN)`).
- **F1 / Dice Coefficient:** Harmonic mean of precision and recall (`2*TP / (2*TP + FP + FN)`), reported at pixel-micro level (`Micro Dice`) and per defective image (`Defect Mean Dice`).
- **IoU (Intersection over Union / Jaccard):** `TP / (TP + FP + FN)` measuring spatial mask overlap strictness.
- **Normal FPR / Normal False Positive Area %:** False alarm rate at calibrated image threshold (PatchCore) or percentage of spurious defect pixels predicted on normal test images (U-Net).

### Honest Performance Limitations

- **PatchCore Lower Recall on `tile` and `metal_nut` Scratches:** At validation-calibrated nominal thresholds (`0.0000` normal FPR across all three categories), PatchCore achieved `1.0000` recall on `bottle`, `0.6667` on `metal_nut` (`5` false negatives across subtle `scratch` and `color` defects), and **`0.1667` recall on `tile`** (`10` false negatives across `glue_strip`, `gray_stroke`, `oil`, and `rough`). Because nominal validation counts are modest (`34`/`36`/`39` images), quantile thresholds are conservative and miss subtle low-contrast texture anomalies on `tile`.
- **Minor U-Net Normal False-Positive Pixels:** Supervised U-Net detects `100%` of defective test images across all categories (`TP > 0` on every defective image) with strong `Micro Dice` (`0.8876–0.9747`), while producing minor false-positive pixels on `2` normal `metal_nut` images (`10–12 px`) and `2` normal `tile` images (`4 px` and `608 px`). This is precisely why dual inspection surfaces both models independently for operator review.

---

## Image Processing and Visualization

### Preprocessing & Validation Pipeline

1. **Upload Guardrails (`InspectionApplicationService`):** Rejects missing files (`400`), empty files (`400`), payloads exceeding `MAX_UPLOAD_SIZE_MB` (default `15 MB`, `413`), unsupported MIME types (`415` — accepts only `image/png`, `image/jpeg`, `image/jpg`), and corrupt/non-decodable byte streams (`422`). Sanitizes client filenames and never relies solely on file extension or MIME header.
2. **Dimension & Tensor Standardization (`ImagePreprocessor`):** Enforces width and height within `[16, 4096]` pixels (`422`), converts to 3-channel RGB, bilinearly resizes to `256x256`, scales pixel values to `[0.0, 1.0]`, and normalizes channels using ImageNet statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
3. **Conservative OpenCV Post-Processing (`DefectPostProcessor`):** Preserves the raw U-Net calibrated binary mask untouched (`apply_morphology=False` by default) and extracts connected-component geometry. Display-only PatchCore min-max scaling (`[0, 1]`) is flagged `visualization_only=True, is_calibrated_probability=False`.

### Visual Artifacts & Telemetry

| Visualization (`artifact_type`) | Meaning & Diagnostic Scope |
|---|---|
| `original_image` | Sanitized PNG encoding of the uploaded product image |
| `patchcore_heatmap` | Color-mapped spatial Euclidean k-NN anomaly response (display-normalized, non-probabilistic) |
| `unet_probability_map` | Per-pixel sigmoid probability heatmap in `[0.0, 1.0]` |
| `unet_binary_mask` | Calibrated binary mask `{0, 1}` thresholded at `0.60` (`bottle`), `0.55` (`metal_nut`), or `0.75` (`tile`) |
| `unet_bbox_overlay` | OpenCV bounding boxes drawn over detected 8-connected regions |
| `composite_visualization` | Side-by-side composite evidence panel combining available model outputs |

**Extracted Telemetry & Semantics:** U-Net executions record `predicted_defect_pixels`, `predicted_defect_area_pct` (percentage of `256x256` = `65,536` processed pixels), `component_count`, per-component `bbox` `[x, y, width, height]` and `centroid` `(x, y)`, and `ModelAgreementState`. Visual artifacts are diagnostic evidence only—they never constitute an automated pass/reject QC sign-off on their own.

---

## Backend API Documentation

All endpoints validate inputs via Pydantic v2, attach `X-Request-ID` correlation headers, and return a uniform JSON `ErrorResponse`:

```json
{
  "error_code": "ERR_AUTHENTICATION_REQUIRED",
  "message": "Authentication required. Sign in to access this resource.",
  "request_id": "550e8400-e29b-41d4-a716-446655440000",
  "details": null
}
```

### Health & Model Catalog Endpoints

| Method | Endpoint | Purpose | Auth Required | Status / Key Behavior |
|---|---|---|---|---|
| `GET` | `/health` | Container liveness probe (no DB/ML dependencies) | Public | `200 OK` (`{"status": "ok"}`) |
| `GET` | `/ready` | Readiness probe checking PostgreSQL (`SELECT 1`), verified categories, and shutdown state | Public | `200 OK` (`"ready"`) or `503` (`"not_ready"`) |
| `GET` | `/models` | Lists approved categories (`bottle`, `metal_nut`, `tile`), protocols, verification status, and calibrated thresholds | Public | `200 OK` (`ModelsCatalogResponse`) |

### Authentication Endpoints (`/auth`)

| Method | Endpoint | Purpose | Auth / CSRF | Status / Key Behavior |
|---|---|---|---|---|
| `POST` | `/auth/register` | Self-service account creation (`role="inspector"` enforced; rejects `role` in body) | Public (Rate-limited) | `201 Created`, sets HttpOnly `vi_session` + `vi_csrf` cookies, `409` duplicate email, `422` validation |
| `POST` | `/auth/login` | Authenticates email/password with optional `remember_me` (7-day server session) | Public (Rate-limited) | `200 OK`, generic `401 ERR_INVALID_CREDENTIALS` on unknown/bad-pw/inactive user |
| `POST` | `/auth/logout` | Revokes active `user_sessions` row in PostgreSQL and clears cookies | Session + `X-CSRF-Token` | `200 OK` (`{"status": "logged_out"}`), `403 ERR_CSRF_FAILED` if missing/invalid CSRF |
| `GET` | `/auth/me` | Validates active server session and restores user profile + CSRF token | Session Cookie | `200 OK` (`AuthSessionResponse`) or `401` |
| `POST` | `/auth/forgot-password` | Password recovery check | Public | Fails closed `503 ERR_PASSWORD_RESET_UNAVAILABLE` (no email delivery configured) |
| `POST` | `/auth/reset-password` | Password reset confirmation | Public | Fails closed `503 ERR_PASSWORD_RESET_UNAVAILABLE` (no email delivery configured) |

### Inspection, Artifact & Analytics Endpoints

| Method | Endpoint | Purpose | Auth / CSRF | Status / Key Behavior |
|---|---|---|---|---|
| `POST` | `/inspections` | Upload multipart `image`, `category`, and `model_mode` (`patchcore`/`unet`/`dual`) for synchronous inspection | Session + `X-CSRF-Token` | `201 Created` (`InspectionResponse`), `401`/`403`/`413`/`415`/`422`/`503`/`504` |
| `GET` | `/inspections/{inspection_id}` | Retrieve persisted inspection record, model executions, QC decision, and artifact links | Session Cookie | `200 OK` (`InspectionResponse`) or `404` |
| `GET` | `/inspections/{inspection_id}/overlay` | Download PNG artifact (`artifact_type` query param; defaults to `composite_visualization`) | Session Cookie | `200 OK` (`image/png`, `X-Artifact-SHA256`, `X-Artifact-Type`), `404`, `500` on hash mismatch |
| `GET` | `/analytics/overview` | SQL-aggregated counts across categories, lifecycle statuses, QC dispositions, and model modes (`category`, `start_date`, `end_date` filters) | Session Cookie | `200 OK` (`AnalyticsOverviewResponse`), `422` invalid range, `503` if DB unavailable |

<details>
<summary>Example Request / Response Payloads (Registration & Inspection)</summary>

**Self-Service Registration (`POST /auth/register`)**

```json
{
  "full_name": "Alex Rivera",
  "email": "inspector@company.com",
  "password": "<meets-10-char-policy>",
  "confirm_password": "<matches-password>"
}
```

Response (`201 Created`, sets `HttpOnly` `vi_session` cookie):

```json
{
  "authenticated": true,
  "user": {
    "id": "550e8400-e29b-41d4-a716-446655440000",
    "full_name": "Alex Rivera",
    "email": "inspector@company.com",
    "role": "inspector",
    "is_active": true,
    "created_at": "2026-12-17T08:00:00Z",
    "last_login_at": "2026-12-17T08:00:00Z"
  },
  "csrf_token": "<session-bound-csrf-token>",
  "expires_at": "2026-12-17T16:00:00Z",
  "remember_me": false
}
```

**Inspection Result Excerpt (`POST /inspections` / `GET /inspections/{inspection_id}`)**

```json
{
  "inspection_id": "1501efde-7200-4923-96e8-b40caf39a1d5",
  "category": "bottle",
  "model_mode": "dual",
  "lifecycle_status": "COMPLETED",
  "model_executions": [
    {
      "model_type": "patchcore",
      "execution_status": "SUCCEEDED",
      "score_space": "unbounded_euclidean_knn_distance",
      "raw_anomaly_score": 4.5123,
      "calibrated_threshold": 3.8991,
      "is_anomaly": true
    },
    {
      "model_type": "unet",
      "execution_status": "SUCCEEDED",
      "score_space": "sigmoid_pixel_probability",
      "calibrated_threshold": 0.6,
      "has_defect_pixels": true,
      "component_count": 1,
      "predicted_defect_pixels": 420,
      "predicted_defect_area_pct": 0.6409
    }
  ],
  "qc_decision": {
    "disposition": "UNDECIDED",
    "operational_status": "POLICY_UNCONFIGURED",
    "model_agreement": "BOTH_DETECTED",
    "reason_codes": [
      "PATCHCORE_ANOMALY_DETECTED",
      "UNET_DEFECT_PIXELS_PRESENT",
      "MODEL_AGREEMENT_ANOMALY",
      "QC_POLICY_UNCONFIGURED"
    ]
  }
}
```

</details>

---

## Frontend Application

The React + TypeScript frontend opens on the authenticated **Welcome / Sign In** experience (`http://localhost:15173/login`) and enforces route guards (`RequireAuth`) around all operational pages:

### Implemented Routes & Pages

| Route | Component | Access | Capabilities |
|---|---|---|---|
| `/login`, `/welcome` | `LoginPage` | Public | Email/password sign-in, password visibility toggle, optional 7-day `remember_me` server session, API connectivity badge, links to Create Account and Forgot Password |
| `/register` | `RegisterPage` | Public | Full name, email, password + confirmation validation, live password policy checklist, least-privilege `inspector` notice (no role selector) |
| `/forgot-password` | `ForgotPasswordPage` | Public | Submits availability check to `/auth/forgot-password` and honestly displays backend `503` unavailability status |
| `/` | `DashboardPage` | Protected | SQL-aggregated metrics (`total_inspections`, lifecycle/QC/category/mode counts), date & category filters, model registry verification summary |
| `/inspections/new` | `NewInspectionPage` | Protected | Category & mode selector, drag/drop PNG/JPEG upload (`<= 15 MB`), preflight validation, multipart submission, automatic redirect to results |
| `/inspections/:inspectionId` | `InspectionResultsPage` | Protected | Displays separate PatchCore distance & U-Net segmentation metrics, `ModelAgreementState`, `QCDisposition`, reason codes, and tabbed overlay viewer (`composite_visualization`, heatmaps, masks, bbox overlay, original) |
| `/inspections/history` | `InspectionHistoryPage` | Protected | UUID inspection lookup (`GET /inspections/{id}`) plus client session history table *(paginated server listing API not yet implemented)* |

### UI Screenshots (Placeholders)

*No UI screenshots are currently committed in the repository. To add verified screenshots later without committing sensitive data, run the app locally on `http://localhost:15173`, capture PNGs into `docs/frontend/screenshots/`, and update the paths below:*

- `Welcome & Sign In Page (/login)` — `[Placeholder: docs/frontend/screenshots/login_welcome.png]`
- `Inspection Dashboard (/)` — `[Placeholder: docs/frontend/screenshots/dashboard.png]`
- `New Inspection & Dual-Model Results (/inspections/:id)` — `[Placeholder: docs/frontend/screenshots/inspection_results_dual.png]`

---

## Database and Persistence

VisionInspect AI persists structured audit metadata in **PostgreSQL 16** (`asyncpg` driver) through SQLAlchemy 2.0 typed declarative models ([src/database/models/](src/database/models/)), asynchronous repositories ([src/database/repositories/](src/database/repositories/)), explicit transaction boundaries (`AsyncUnitOfWork` in [unit_of_work.py](src/database/unit_of_work.py)), and deterministic **Alembic** migrations ([alembic/versions/](alembic/versions/)). Raw image binaries and generated PNG overlays are stored outside PostgreSQL in `LocalFileArtifactStore` backed by the persistent Docker volume `inspection_artifacts`.

*(Note: If pgAdmin or another GUI client is used during development, it serves solely as an administrative viewer/query client—PostgreSQL inside the `postgres` container is the authoritative database engine.)*

### Entity-Relationship Diagram

```mermaid
erDiagram
    users {
        uuid id PK
        string full_name
        string email UK
        string password_hash
        string role
        boolean is_active
        datetime created_at
        datetime updated_at
        datetime last_login_at
    }
    user_sessions {
        uuid id PK
        uuid user_id FK
        string token_hash UK
        string csrf_token_hash
        boolean remember_me
        datetime created_at
        datetime expires_at
        datetime revoked_at
        datetime last_seen_at
    }
    inspections {
        uuid id PK
        string category
        string execution_mode
        string lifecycle_status
        datetime created_at
        datetime completed_at
        string original_filename
        string original_image_sha256
        int image_width
        int image_height
        float total_duration_ms
    }
    model_executions {
        uuid id PK
        uuid inspection_id FK
        string category
        string model_type
        string execution_status
        string score_space
        float raw_anomaly_score
        float calibrated_threshold
        boolean is_anomaly
        boolean has_defect_pixels
        int component_count
        int predicted_defect_pixels
        float predicted_defect_area_pct
    }
    qc_decisions {
        uuid id PK
        uuid inspection_id FK
        string category
        string disposition
        string operational_status
        string model_agreement
        string policy_version
        boolean policy_configured
        json reason_codes
        text explanation
        datetime decided_at
    }
    artifact_metadata {
        uuid id PK
        uuid inspection_id FK
        string artifact_type
        string storage_key UK
        string content_type
        int size_bytes
        string sha256
        datetime created_at
    }

    users ||--o{ user_sessions : "owns (CASCADE)"
    inspections ||--o{ model_executions : "records (CASCADE)"
    inspections ||--o{ qc_decisions : "evaluates (CASCADE)"
    inspections ||--o{ artifact_metadata : "references (CASCADE)"
```

### Migrations & Volume Persistence

- `001_initial_schema`: Creates `inspections`, `model_executions` (unique `(inspection_id, model_type)`), `qc_decisions`, and `artifact_metadata` (unique `storage_key` and `(inspection_id, artifact_type)`).
- `002_auth_users_and_sessions`: Non-destructively adds `users` and `user_sessions`, preserving all pre-existing inspection, execution, QC decision, and artifact rows (`25` inspections / `47` executions / `25` QC decisions / `145` artifacts verified intact before and after upgrade).
- All database relationships enforce `lazy="raise"` with explicit `selectinload`/`joinedload` queries in repositories to prevent accidental N+1 loading.

---

## Authentication and Security

```mermaid
sequenceDiagram
    participant Client as Browser SPA
    participant FastAPI as FastAPI + AuthDependencies
    participant Limiter as AuthRateLimiter
    participant Argon as Argon2id Hasher
    participant DB as PostgreSQL (users, user_sessions)

    Client->>FastAPI: POST /auth/login (email, password, remember_me)
    FastAPI->>Limiter: Check IP + account sliding window
    Limiter-->>FastAPI: Allowed (or 429 Retry-After)
    FastAPI->>DB: Lookup normalized email
    alt Unknown / Wrong Password / Inactive User
        FastAPI->>Argon: Verify hash or dummy Argon2id digest
        FastAPI-->>Client: 401 ERR_INVALID_CREDENTIALS (generic message)
    else Valid Active User
        FastAPI->>Argon: Verify Argon2id password_hash
        FastAPI->>DB: Insert UserSessionORM (SHA-256 token_hash & csrf_token_hash)
        FastAPI-->>Client: 200 OK + HttpOnly vi_session + vi_csrf + csrf_token
    end
    Client->>FastAPI: POST /inspections (vi_session cookie + X-CSRF-Token)
    FastAPI->>DB: Validate active, unrevoked, unexpired session
    FastAPI->>FastAPI: Constant-time check sha256(X-CSRF-Token) == csrf_token_hash
```

### Implemented Security Controls

- **Argon2id Password Hashing:** Configured via `argon2-cffi==25.1.0` (`type=Argon2Type.ID`, `memory_cost=19456` KiB, `time_cost=2`, `parallelism=1`, `hash_len=32`, `salt_len=16`). Plaintext passwords are never stored, logged, returned in JSON responses, or saved in `localStorage`.
- **Password Complexity Policy:** Enforced identically on frontend validation and backend Pydantic schemas (`10–128` characters, at least `1` uppercase letter, `1` lowercase letter, `1` digit, `1` special character, no control characters, matching confirmation).
- **Server-Managed HttpOnly Cookie Sessions:** Raw random 256-bit tokens live strictly in the `vi_session` HttpOnly cookie (`SameSite=lax`; `Secure=True` automatic in `staging`/`production`), while PostgreSQL stores only SHA-256 digests (`token_hash`). Default sessions expire in `480` minutes (`AUTH_SESSION_TTL_MINUTES`); optional `remember_me` extends cookie and DB expiry to `7` days (`AUTH_REMEMBER_ME_DAYS`).
- **Session Revocation on Logout:** `POST /auth/logout` marks `revoked_at` in PostgreSQL and deletes cookies, immediately invalidating replayed tokens.
- **CSRF Protection:** State-changing authenticated endpoints (`POST /inspections`, `POST /auth/logout`) enforce double-submit verification matching `X-CSRF-Token` against both `vi_csrf` and server `csrf_token_hash` via `hmac.compare_digest`.
- **Strict Credentialed CORS:** `CORSMiddleware` enables `allow_credentials=True` exclusively for explicit `http://`/`https://` origins; `Settings` rejects wildcard `"*"` origins.
- **Rate Limiting & Anti-Enumeration:** `AuthRateLimiter` throttles login (`10` attempts / `60s`) and registration (`5` attempts / `300s`) returning `429` with `Retry-After`. Failed logins execute dummy Argon2id verification on missing emails and return identical `401` messages across unknown, wrong-password, and inactive accounts.
- **Least-Privilege Role Assignment:** `POST /auth/register` uses `ConfigDict(extra="forbid")` (`422` on any `role` field) and hardcodes `role="inspector"`; privileged roles (`qa_lead`, `admin`) require out-of-band administrative assignment.
- **Fail-Closed Password Recovery:** `POST /auth/forgot-password` and `/auth/reset-password` return `503 ERR_PASSWORD_RESET_UNAVAILABLE` while `PASSWORD_RESET_DELIVERY_CONFIGURED=false` instead of exposing or mocking reset tokens.

*(Disclaimer: While built with defense-in-depth controls, this platform has not undergone an external third-party penetration test or formal compliance certification.)*

---

## Quality Control Decision Engine

Implemented as a pure, stateless domain layer in [src/quality/](src/quality/) (`QCDecisionEngine` in [decision_engine.py](src/quality/decision_engine.py)), completely decoupled from ML model weights and calibration files.

### Deterministic Rule Evaluation Precedence

1. Invalid `InspectionEvidence` or category mismatch against `QCPolicyConfig` -> raises structured `QualityControlError`.
2. Zero available/succeeded models -> `UNDECIDED` (`MODEL_UNAVAILABLE` / `ERROR`).
3. Any required model unavailable/failed (e.g., partial failure in `dual` mode) -> `UNDECIDED` (`MODEL_UNAVAILABLE`).
4. Category policy has `policy_configured: false` -> `UNDECIDED` (`POLICY_UNCONFIGURED`, reason `QC_POLICY_UNCONFIGURED`).
5. Enabled policy rule missing required numeric thresholds -> `UNDECIDED` (`DEGRADED_UNDECIDED`).
6. Critical rejection rule matched -> `REJECT`.
7. Rework rule matched -> `REWORK`.
8. Review / disagreement rule matched -> `REVIEW`.
9. Acceptance conditions satisfied -> `PASS`.
10. Fallback -> `UNDECIDED`.

### Shipped Policy State (`UNDECIDED` Fail-Safe)

All shipped category policy files ([configs/quality/bottle.yaml](configs/quality/bottle.yaml), [metal_nut.yaml](configs/quality/metal_nut.yaml), [tile.yaml](configs/quality/tile.yaml)) intentionally set `policy_configured: false` and `approval_status: UNAPPROVED_PENDING_ORG_SPEC`. Because manufacturing scrap, rework, and acceptance tolerances belong to the plant's quality engineering authority rather than ML developers, the engine records observed ML evidence, `ModelAgreementState`, evaluated/skipped rule IDs, and reason codes while safely returning **`UNDECIDED`**.

---

## Docker and Deployment Architecture

The local containerized platform runs four coordinated Compose services defined in [docker-compose.yml](docker-compose.yml):

| Service | Image / Build | Internal Port | Host Port (Verification Config) | User / Healthcheck |
|---|---|---:|---:|---|
| **`postgres`** | `postgres:16-alpine` | `5432` | `127.0.0.1:${POSTGRES_PORT:-5432}` (`55432` in verify env) | `pg_isready` check every 5s; volume `postgres_data` |
| **`migrate`** | [Dockerfile](Dockerfile) (`python:3.11-slim`) | — | — | Runs `alembic upgrade head` once `postgres` is healthy; exits `0` |
| **`backend`** | [Dockerfile](Dockerfile) (`python:3.11-slim`) | `8000` | `127.0.0.1:${BACKEND_PORT:-8000}` (`18000` in verify env) | Non-root user `visioninspect`; polls `/ready`; volume `inspection_artifacts` |
| **`frontend`** | [frontend/Dockerfile](frontend/Dockerfile) (`nginxinc/nginx-unprivileged:1.27-alpine`) | `8080` | `127.0.0.1:${FRONTEND_PORT:-5173}` (`15173` in verify env) | Unprivileged Nginx; polls `/healthz`; static bundle from `node:20-alpine` |

### Verified Docker Operations

```bash
# Build and start all services cleanly in the isolated verification project
docker compose -p visioninspect-5g-verify up -d --wait

# Inspect container health and migration completion
docker compose -p visioninspect-5g-verify ps -a

# Tail backend or PostgreSQL logs (never prints .env secrets)
docker compose -p visioninspect-5g-verify logs -f backend

# Gracefully stop containers while preserving PostgreSQL and artifact named volumes
docker compose -p visioninspect-5g-verify stop
```

*Note: All Docker Compose verification strictly reflects a **local Docker deployment** bound to `127.0.0.1`. Cloud/AWS deployment has not been executed or verified in this repository.*

---

## Testing and Verification

Verified test and runtime execution results documented across Phase 5H ([visioninspect_phase_5h_e2e_validation.md](docs/testing/visioninspect_phase_5h_e2e_validation.md)) and Phase 5I.1 ([phase_5i_1_authentication_report_20261217_1300.md](docs/testing/phase_5i_1_authentication_report_20261217_1300.md)):

| Verification Level | Command / Scope | Observed Result |
|---|---|---|
| **Full Python Suite (Unit + ML + QC + Concurrency + DB + Auth + E2E)** | `python -m pytest -v` | **264 passed, 0 failed, 0 skipped** (`27` test modules, 1 expected torch pickle protocol 4 warning) |
| **TypeScript Typecheck** | `cd frontend && npm run typecheck` (`tsc -b`) | **0 errors** |
| **Frontend Linter** | `cd frontend && npm run lint` (`eslint .`) | **0 errors, 0 warnings** |
| **Frontend Unit & Routing Tests** | `cd frontend && npm test` (`vitest run`) | **7 test files passed (7), 21 tests passed (21)** |
| **Frontend Production Bundle** | `cd frontend && npm run build` (`vite build`) | **1615 modules transformed**, built cleanly |
| **Real Checkpoint 9-Cell Matrix** | `test_phase5h_e2e_validation.py` | Verified `bottle`, `metal_nut`, `tile` × `patchcore`, `unet`, `dual` on approved `val_manifest.json` images |
| **Timeout & Concurrency Hardening** | `tests/test_api_inference_concurrency.py` | All `10` bounded-permit, timeout (`504`), cancellation, exception recovery, and drain scenarios passed |
| **Live Docker + PostgreSQL 16 Verification** | Rebuilt Compose stack + `verify_phase5i1_live.py` + `psql` | Verified Alembic `002_auth_users_and_sessions`, `25` prior inspections preserved, Argon2id registration/login/logout/CSRF/`401`/`503` behavior, and overlay persistence across restarts |

---

## Project Structure

```text
Manufacturing-Defect-Detection-and-Automated-Quality-Inspection-Platform/
├── alembic/                         # Async Alembic environment & schema migrations (001, 002)
├── artifacts/
│   ├── models/                      # Frozen Protocol A/B PatchCore banks & U-Net checkpoints (SHA-256 verified)
│   └── reports/                     # Calibration JSONs, training curves, & Protocol B comparative benchmarks
├── configs/
│   ├── categories/                  # Verified model paths, thresholds, & SHA-256 metadata per category
│   └── quality/                     # Fail-safe QC policies (policy_configured: false by default)
├── data/
│   ├── reports/                     # Dataset manifests & statistical EDA validation outputs
│   └── splits/                      # Deterministic Protocol A & Protocol B train/val/test split manifests
├── docs/                            # Architecture specs, dataset readiness, backend/frontend & test reports
├── frontend/
│   └── src/
│       ├── app/                     # Root App, AuthProvider, BackendStatusProvider, & AppRoutes
│       ├── components/              # AuthLayout, RequireAuth, AppShell, results viewers, analytics cards
│       ├── hooks/                   # AuthContext, BackendStatusContext, async resource hooks
│       ├── pages/                   # Login, Register, ForgotPassword, Dashboard, NewInspection, Results, History
│       ├── services/                # ApiClient (cookies + CSRF), authService, inspectionService, analyticsService
│       ├── styles/                  # CSS design tokens and responsive application styles
│       ├── test/                    # Vitest + React Testing Library suites (21 tests)
│       ├── types/                   # TypeScript interfaces mirroring backend Pydantic schemas
│       └── utils/                   # Upload, UUID, email, & password policy validators
├── notebooks/
│   ├── patchcore/                   # Experimental notebook (protected byte-for-byte)
│   └── unet/                        # U-Net Colab training documentation & notebooks
├── scripts/                         # Reproducible data/Colab bundle & Protocol B preparation scripts
├── src/
│   ├── api/                         # FastAPI app, lifespan, dependencies, middleware, auth, routes, schemas, services
│   ├── core/                        # Pydantic Settings v2 runtime & security validation
│   ├── database/                    # SQLAlchemy 2.0 ORM entities, AsyncUnitOfWork, & repositories
│   ├── dataset/                     # MVTec AD acquisition, manifest validation, EDA, deterministic splits
│   ├── evaluation/                  # Protocol B comparative evaluation harness
│   ├── inference/                   # ModelRegistry, PatchCoreRunner, UNetRunner, InferenceDispatcher
│   ├── models/                      # PatchCore (backbone, coreset, bank, scorer) & ResNet18UNet architectures
│   ├── postprocessing/              # OpenCV geometry extraction & PNG overlay Visualizer
│   ├── preprocessing/               # RGB standardization, validation, mask alignment, & augmentations
│   ├── quality/                     # Pure fail-safe QCDecisionEngine, rules, enums, & explanations
│   └── storage/                     # ArtifactStore interface & atomic LocalFileArtifactStore
├── tests/                           # 27 pytest modules (264 tests across ML, QC, API, auth, DB, concurrency)
├── .env.example                     # Safe placeholder environment template (no real secrets)
├── docker-compose.yml               # Postgres 16, migrate, backend, & frontend orchestration
├── Dockerfile                       # Multi-layer non-root CPU PyTorch + FastAPI image
├── LICENSE                          # MIT License
└── requirements.txt                 # Pinned Python 3.11 dependencies
```

---

## Limitations and Future Scope

### Current Limitations

- **Unconfigured Organization QC Policies:** Shipped policies in `configs/quality/` safely return `UNDECIDED` (`POLICY_UNCONFIGURED`) until a plant QA engineer configures verified defect area/count tolerances.
- **Unavailable Password Recovery Delivery:** `/auth/forgot-password` and `/auth/reset-password` intentionally fail closed (`503 ERR_PASSWORD_RESET_UNAVAILABLE`) because no SMTP/email delivery provider is integrated.
- **No Automated Headless Browser UI Run:** Frontend authentication and inspection workflows were verified via Vitest (`jsdom`), TypeScript/ESLint/Vite builds, and live Docker HTTP integration rather than a live Playwright/Selenium browser automation script.
- **No Server-Paginated History Endpoint:** `GET /analytics/overview` aggregates SQL metrics and `GET /inspections/{id}` retrieves individual records, while paginated list search (`GET /inspections`) is not yet exposed via HTTP (repository support exists in `InspectionRepository.list_inspections`).
- **Pre-Cached ResNet18 Requirement:** Offline container execution requires `resnet18-f37072fd.pth` mounted via `TORCH_HUB_CHECKPOINTS_DIR`.
- **Tile Anomaly Recall Sensitivity:** PatchCore misses low-contrast texture anomalies on `tile` (`0.1667` recall at `0.0000` normal FPR); supervised U-Net compensates strongly on known `tile` defect types (`0.9417` Micro Dice).

### Planned Future Scope

- Configure organization-approved `bottle`, `metal_nut`, and `tile` QC acceptance rules (`PASS` / `REVIEW` / `REWORK` / `REJECT`).
- Integrate SMTP / transactional email delivery for token-verified password resets and add an administrative RBAC user-management portal.
- Expose paginated inspection history (`GET /inspections`) and multi-user ownership/filtering.
- Externalize rate-limiting state (e.g., Redis) for multi-replica backend scaling and add observability telemetry (Prometheus/OpenTelemetry).
- Expand beyond MVTec AD's three categories with domain-specific industrial cameras and human-in-the-loop feedback loops.

---

## Contributing Guidelines — Interns / Collaborators

Repository URL:
`https://github.com/springboardmentor443m-coder/Manufacturing-Defect-Detection-and-Automated-Quality-Inspection-Platform.git`

### Branch Workflow

All interns added as collaborators to this repository must follow the branch workflow below. **Direct commits or pushes to the `main` branch are not allowed.**

> Note: `main` only contains `LICENSE` and `README.md` — it is not used for active development. There is no need to pull the latest `main` into your branch at any point.

#### 1. Branch Naming

- Every intern must create their own branch off `main`, named after themselves.
- Suggested naming convention: `firstname-lastname` (all lowercase, hyphen-separated).
  - Examples: `john-doe`, `aisha-khan`

#### 2. How to Create Your Branch

**Option A — Clone and push (recommended)**

```bash
git clone https://github.com/springboardmentor443m-coder/Manufacturing-Defect-Detection-and-Automated-Quality-Inspection-Platform.git

cd Manufacturing-Defect-Detection-and-Automated-Quality-Inspection-Platform

git checkout -b your-name

# Make your changes

git add .
git commit -m "Describe your change here"
git push origin your-name
```

**Option B — GitHub UI upload**

1. Open the repository on GitHub.
2. Switch the branch dropdown from `main` to your own branch (create it first via **Branch: main → View all branches → New branch**, named after yourself).
3. Select **Add file → Upload files** to upload your code.
4. Commit directly to your own branch (never to `main`).

#### 3. Contribution Rules

- Do **not** push or upload code directly to `main`.
- Do **not** push code to another intern's branch.
- Only push/upload code to the branch carrying your own name.
- Push/upload your work regularly as progress is made.
- Pull requests are not required — each intern's branch itself is their deliverable.

#### 4. Contribution Permission Summary

| Action | Allowed? |
|---|---|
| Push directly to `main` | No |
| Create your own branch from `main` | Yes |
| Push/upload code to your own branch | Yes |
| Push/upload code to another intern's branch | No |
| Open a Pull Request | Not required |

---

## Requirements and Technology Stack

| Layer | Technologies & Verified Versions | Source Manifest |
|---|---|---|
| **Backend API** | Python `3.11`, FastAPI `0.115.6`, Uvicorn `0.34.0`, Pydantic `2.12.5`, pydantic-settings `2.12.0`, `python-multipart` `0.0.32` | [requirements.txt](requirements.txt), [Dockerfile](Dockerfile) |
| **Machine Learning & Vision** | PyTorch `2.13.0` (`+cpu` in Docker), torchvision `0.28.0`, NumPy `2.4.6`, SciPy `1.17.1`, scikit-learn `1.9.0`, OpenCV headless `5.0.0.93`, Pillow `10.4.0`, PyYAML `6.0.3` | [requirements.txt](requirements.txt) |
| **Database & Migrations** | PostgreSQL `16-alpine`, SQLAlchemy `2.0.51`, Alembic `1.20.1`, asyncpg `0.32.0` | [requirements.txt](requirements.txt), [docker-compose.yml](docker-compose.yml) |
| **Authentication & Security** | `argon2-cffi` `25.1.0` (Argon2id), server HttpOnly sessions, SHA-256 token & CSRF digests | [requirements.txt](requirements.txt), [src/api/auth_security.py](src/api/auth_security.py) |
| **Frontend Application** | React `18.3.1`, TypeScript `5.6.3`, Vite `5.4.21` (`@vitejs/plugin-react` `4.3.4`), `react-router-dom` `6.28.0`, `lucide-react` `0.460.0` | [frontend/package.json](frontend/package.json) |
| **Containerization & Serving** | Docker Compose, `node:20-alpine` builder, `nginxinc/nginx-unprivileged:1.27-alpine` static server | [Dockerfile](Dockerfile), [frontend/Dockerfile](frontend/Dockerfile), [docker-compose.yml](docker-compose.yml) |
| **Testing & Code Quality** | pytest `9.0.2`, HTTPX `0.28.1`, Vitest `2.1.9`, `@testing-library/react` `16.0.1`, `@testing-library/user-event` `14.5.2`, `jsdom` `25.0.1`, ESLint `9.15.0` | [requirements.txt](requirements.txt), [frontend/package.json](frontend/package.json) |

---

## License

This project is released under the [MIT License](LICENSE).
