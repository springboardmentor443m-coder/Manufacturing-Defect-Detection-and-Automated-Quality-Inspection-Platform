# Deployment Guide

VisionInspect AI runs as three containers:

| Container | Image | Role |
|---|---|---|
| `db` | `postgres:16-alpine` | Users, batches, predictions, assessments |
| `backend` | `backend/Dockerfile` (Python 3.12, FastAPI, CPU-only PyTorch, ResNet-18 weights built in) | API, inspection workers, models |
| `web` | `frontend/Dockerfile` (React build served by Nginx) | UI on port 80, proxies `/api` to the backend |

Persistent data:
- `pgdata` volume: the database
- `storage` volume: uploaded images, heatmaps, masks and thumbnails
- `./backend/models`, mounted: the trained detector and classifier weights
- `./data`, mounted read-only: the MVTec AD dataset (optional)

```
Browser ──► Nginx (web:80) ──/api──► FastAPI (backend:8000) ──► PostgreSQL (db:5432)
                 │                         ├── /app/models   (PatchCore + classifiers)
                 └── React SPA             ├── /app/storage  (images, heatmaps)
                                           └── /data         (MVTec AD, read-only)
```

---

## Live deployment

| Part | Where | URL |
|---|---|---|
| Website (React, HTTPS) | Vercel, Hobby plan (free) | **https://visioninspect-five.vercel.app** |
| API, models and database | Azure for Students VM: `visioninspect-vm`, resource group `visioninspect-rg`, India South Central, Standard_B2s (2 vCPU, 4 GB) | http://172.198.69.245 (Vercel proxies `/api/*` here) |

- **Admin password:** a random one generated on the VM. To read it:
  `ssh -i ~/.ssh/visioninspect_azure azureuser@<ip> "grep FIRST_ADMIN_PASSWORD ~/visioninspect/.env.production"`
- **Save credit:** run `az vm deallocate -g visioninspect-rg -n visioninspect-vm` between demos, and `az vm start …` to bring it back. The landing page on Vercel stays up while the VM is stopped.
- **If the VM's IP changes** after a restart:
  1. run `bash deploy/vercel/configure.sh http://<new-ip>`
  2. then run `cd frontend && npx vercel deploy --prod`

**What we learned on the student subscription:**
- Only 5 regions are allowed, and every B-series size is blocked in Central India, so the VM runs in **India South Central**.
- The Compute and Network providers had to be registered first.
- Azure CLI's `--generate-ssh-keys` breaks on a Windows user name containing a space, so the script uses its own key.

## 1. Requirements

- A Linux VM with **8 GB RAM** (PyTorch plus PostgreSQL plus Nginx), 2 vCPUs and a disk of **64 GB or more** (the dataset is 5 GB, plus Docker images).
  - Azure `Standard_B2ms` and AWS `t3.large` both fit, at about US$60/month while running.
- Docker Engine with the Compose plugin (`deploy/vm/setup.sh` installs them).
- The **trained models** from `backend/models/`. They're git-ignored, so train them (`python scripts/train_detector.py && python scripts/train_classifier.py`) or copy them from your machine.

## 2. Configuration

`cp .env.production.example .env.production`, then fill it in:

| Variable | Notes |
|---|---|
| `POSTGRES_PASSWORD` | Database password |
| `JWT_SECRET` | **At least 32 random characters.** The backend refuses to start in production otherwise. |
| `FIRST_ADMIN_EMAIL` / `FIRST_ADMIN_PASSWORD` | First admin account, created on the first start. **Must not be `Admin@123`.** |
| `HTTP_PORT` | Defaults to 80 |

`deploy/vm/setup.sh` generates all of these secrets automatically.

## 3. Deploy

### Option A: any Ubuntu VM (one command)
```bash
ssh <user>@<vm-ip>
curl -fsSL https://raw.githubusercontent.com/tanishasharma1827/infosysspringinternship/main/deploy/vm/setup.sh | bash
# from your machine: copy the trained models, then restart the backend
scp -r backend/models/* <user>@<vm-ip>:~/visioninspect/backend/models/
ssh <user>@<vm-ip> "cd ~/visioninspect && sudo docker compose -f docker-compose.prod.yml --env-file .env.production restart backend"
```

### Option B: Azure (Azure CLI)
```bash
az login                              # opens a browser; you sign in yourself
bash deploy/azure/deploy.sh           # resource group + VM + port 80 + install + model upload
```
To change the defaults: `LOCATION=centralindia VM_SIZE=Standard_B2ms RG=visioninspect-rg bash deploy/azure/deploy.sh`.
To stop paying, run `az vm deallocate -g visioninspect-rg -n visioninspect-vm`. To remove everything, run `az group delete -n visioninspect-rg`.

### Option C: AWS (AWS CLI)
```bash
aws configure                         # your own access keys
KEY_NAME=<your-ec2-keypair> bash deploy/aws/deploy.sh
```

### Option D: locally with Docker Desktop
```bash
cp .env.production.example .env.production   # fill in the secrets
docker compose -f docker-compose.prod.yml --env-file .env.production up -d --build
# → http://localhost
```

## 4. After deploying

```bash
curl http://<host>/api/health          # liveness  → {"status":"ok"}
curl http://<host>/api/health/ready    # readiness → database, storage, number of detectors/classifiers
```

`ready` must report `detectors: 15, classifiers: 15`. If it shows 0, the models weren't copied.

Then:
1. Sign in as the admin.
2. Go to **Users & Roles** and create the quality engineer and supervisor accounts.
3. Optionally upload the dataset (`rsync -a data/mvtec_anomaly_detection <vm>:~/visioninspect/data/`) to enable **MVTec Dataset** import and the **Line Camera**.

## 5. Operations

| Task | Command (in `~/visioninspect`) |
|---|---|
| Logs | `docker compose -f docker-compose.prod.yml logs -f backend` |
| Update to the latest code | `git pull && docker compose -f docker-compose.prod.yml --env-file .env.production up -d --build` |
| Database backup | `docker compose -f docker-compose.prod.yml exec db pg_dump -U visioninspect visioninspect > backup.sql` |
| Re-apply models or rules to stored results | `docker compose -f docker-compose.prod.yml exec backend python scripts/reassess.py` |
| Retrain one product | `docker compose -f docker-compose.prod.yml exec backend python scripts/train_detector.py bottle` (needs `/data`) |

## 6. Continuous integration

`.github/workflows/ci.yml` runs on every push to `main` and `milestone-*`, and on pull requests:
1. **Backend:** installs dependencies (CPU-only PyTorch) and runs `pytest`. The suite is fully offline, using a synthetic dataset and a random-weight backbone.
2. **Frontend:** runs `npm ci && npm run build`.
3. **Docker:** builds both production images.

## 7. Scaling notes

- The backend runs **one Uvicorn worker**. Inspection and training run in background threads, and models are cached in memory per process. To scale out, move inspection to a task queue (for example Celery with Redis) and run several API workers.
- Inference is CPU-only, at about 120 ms per 900 px image (see `docs/PERFORMANCE.md`). A GPU build of PyTorch would speed up the backbone 10–50×. Change the torch pin and the base image to do that.
