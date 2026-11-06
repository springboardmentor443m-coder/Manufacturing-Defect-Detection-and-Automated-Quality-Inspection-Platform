# VisionInspect AI: Performance Report

Measured 2026-11-06T15:07:17+00:00 by `backend/scripts/benchmark.py` against `http://127.0.0.1:8000`.

**Test machine:** a Windows 11 laptop with 8 GB RAM (about 1 GB free during the test), CPU only, no GPU, and SQLite in development mode.
Production (PostgreSQL in Docker on an 8 GB cloud VM) should be the same or faster.

## Inspection speed (image processing speed)

| Stage | Result |
|---|--:|
| Full pipeline: decode → detect → heatmap → localise → classify → severity → decision → save, on 900 px MVTec images | **131 ms/image (7.63 img/s)** |
| Preprocessing pipeline (resize → bilateral denoise → CLAHE → edge map, plus features before and after, returned as images) | 175.7 ms per request |

Optimisation in Milestone 4 (same batch of 40 bottle images, same results):

| | Before | After |
|---|--:|--:|
| Full pipeline | 199 ms/image (5.0 img/s) | **118 ms/image (8.5 img/s): 1.7× faster** |

How: images are processed **8 per CNN forward pass**, the **classifier reuses the detection features** instead of running the backbone a second time, defect regions are found at ≤256 px, and heatmap PNGs use fast compression.

## Dashboard responsiveness optimisation (Milestone 4)

The batch list and the dashboard's recent batches used to load **every image, prediction and assessment row** just to count them.
They now use 3 SQL aggregate queries (`routers/batches.py: batch_summaries`). A test checks that the results are identical to the row-by-row version for every batch.

| `/api/batches?limit=50` (451 parts in 53 batches) | Before | After |
|---|--:|--:|
| 1 client, p50 | 65.5 ms | **14.4 ms** |
| 8 concurrent clients, p50 | 947 ms | **163 ms** |
| 8 concurrent clients, throughput | 8.5 req/s | **49 req/s (5.8×)** |
| `/api/dashboard/stats`, 1 client, p50 | 35.5 ms | **16.8 ms** |

## API response time (single client, 20 requests each)

| Endpoint | p50 | p95 |
|---|--:|--:|
| `/api/health` | 5.0 ms | 30.4 ms |
| `/api/auth/me` | 6.7 ms | 8.1 ms |
| `/api/dashboard/stats` | 19.0 ms | 38.7 ms |
| `/api/batches?limit=50` | 16.2 ms | 31.8 ms |
| `/api/batches/2` | 19.4 ms | 25.5 ms |
| `/api/images/2/thumb` | 9.9 ms | 12.4 ms |
| `/api/dashboard/detection` | 35.6 ms | 55.2 ms |
| `/api/analytics/defects?days=30` | 72.7 ms | 316.3 ms |
| `/api/analytics/spc` | 44.9 ms | 80.3 ms |
| `/api/reports/production?days=30` | 82.2 ms | 93.5 ms |
| `/api/quality/review-queue` | 22.0 ms | 36.1 ms |

## Concurrent clients

| Clients | Endpoint | p50 | p95 | Throughput | Errors |
|--:|---|--:|--:|--:|--:|
| 1 | `/api/dashboard/stats` | 18.8 ms | 39.4 ms | 44.5 req/s | 0 |
| 1 | `/api/batches?limit=50` | 18.7 ms | 39.0 ms | 45.3 req/s | 0 |
| 4 | `/api/dashboard/stats` | 70.5 ms | 91.7 ms | 55.3 req/s | 0 |
| 4 | `/api/batches?limit=50` | 61.5 ms | 83.1 ms | 63.4 req/s | 0 |
| 8 | `/api/dashboard/stats` | 154.2 ms | 538.2 ms | 35.7 req/s | 0 |
| 8 | `/api/batches?limit=50` | 112.4 ms | 150.1 ms | 66.9 req/s | 0 |

## Inspection while the dashboards are in use

Batch #2 (40 images) was re-inspected in the background while 4 simulated operators each refreshed `/api/dashboard/stats` about once a second:

- The inspection finished in **5.2 s** (7.63 img/s).
- Over the same period the dashboard served 20 requests, with p50 **61.2 ms** and p95 96.3 ms. The UI stays responsive while models run.

## Frontend load size (production build)

| | Before (one bundle) | After (route-level code splitting) |
|---|--:|--:|
| JavaScript downloaded for the landing and login pages | ~740 KB (~205 KB gzip) | **~250 KB (~78 KB gzip)** |
| Charts library (447 KB) | always | only when a chart page opens |
| Each console page | in the main bundle | its own 4–22 KB chunk |
