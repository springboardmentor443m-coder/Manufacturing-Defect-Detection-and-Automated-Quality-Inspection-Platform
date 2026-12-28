# SETUP.md: how to switch VisionInspect AI back on (and off)

> **For AI agents and humans.** Read this file top to bottom before you touch any infrastructure.
> It describes the exact deployed resources, the safe order to start them, how to check they work,
> and the traps we already hit. The owner is a student on **Azure for Students** credit, so
> **always switch things off again after a demo** (section 6).

---

## 0. Current state (last updated 2026-11-07)

| Part | Where | State |
|---|---|---|
| Website (React build, HTTPS) | Vercel project **`goat-7fb8/visioninspect`**, production URL **https://visioninspect-five.vercel.app** | **Always on** (free Hobby plan, no credit used). The landing page works; sign-in needs the backend. |
| Backend (FastAPI, PostgreSQL, Nginx, ML models) in Docker | Azure VM **`visioninspect-vm`**, resource group **`visioninspect-rg`**, region **`indiasouthcentral`**, size **Standard_B2s** (2 vCPU, 4 GB), Ubuntu 24.04 | **Deallocated** (switched off; compute costs nothing) |
| VM public IP | `visioninspect-vmPublicIP`, **172.198.69.245**, **Static** (Standard SKU) | Kept: **the IP does not change** when the VM restarts |
| VM OS disk | 64 GB, switched to **StandardSSD_LRS** while idle (it was Premium) | Kept: all data (database, images, models) is on it |
| Local dev servers on the laptop | backend `:8000`, Vite `:5173` | Off |
| Azure subscription | "Azure for Students", subscription id `e0416632-efe2-4c10-a928-baa58489f3ff`, tenant `vit.edu.in` | Active |

**Idle cost** while deallocated: roughly a few US$ a month (static IP plus Standard SSD disk).
**Running cost:** about US$1 a day.

The Vercel site proxies `/api/*` to `http://172.198.69.245` (see `frontend/vercel.json`). Because the IP is static, **no Vercel change is needed after a restart**.

---

## 1. Prerequisites on the laptop (Windows 11)

- Repository: `E:\infosysspringinternship` (GitHub `tanishasharma1827/infosysspringinternship`, **private**, default branch `main`)
- Azure CLI (`az`) is installed.
  - Run Azure commands from **Git Bash** (the Claude Code Bash tool) or PowerShell; both work.
- Node 22 and npm.
  - ⚠️ **Run `npm` / `npx` from PowerShell, not Git Bash.**
  - In Git Bash, npm fails with `The "file" argument must be of type string. Received undefined`. That's a Windows shell quirk, not a real error.
- SSH key for the VM: **`~/.ssh/visioninspect_azure`** (`C:\Users\TANISHA SHARMA\.ssh\visioninspect_azure`). VM user: **`azureuser`**.
- Logins that **only the owner can do** (an agent must ask the user to run these and wait):
  - `az login`: in Claude Code the user types `! az login` and picks **tanisha.sharma@vit.edu.in**.
  - `npx vercel login`: only needed to redeploy the frontend. Start it in PowerShell. It prints a device URL `https://vercel.com/oauth/device?user_code=XXXX-XXXX`, and **the user** approves it in the browser.

Check the logins:
```bash
az account show --query "{sub:name, user:user.name}" -o table      # should say "Azure for Students"
```

---

## 2. Switch ON for a demo (about 3–5 minutes)

```bash
# 1. Start the VM (the containers restart on their own: they use "restart: unless-stopped")
az vm start -g visioninspect-rg -n visioninspect-vm

# 2. Optional, for a smoother demo: switch the disk back to Premium SSD (only possible while the VM is deallocated, so do it BEFORE step 1)
#    D=$(az vm show -g visioninspect-rg -n visioninspect-vm --query storageProfile.osDisk.name -o tsv)
#    az disk update -g visioninspect-rg -n "$D" --sku Premium_LRS

# 3. Wait for the API (first boot after a start can take 1–2 minutes)
for i in $(seq 1 30); do curl -fsS -m 5 http://172.198.69.245/api/health && break; sleep 10; done; echo

# 4. Verify
curl -s http://172.198.69.245/api/health/ready                          # expect: "status":"ready", detectors 3, classifiers 3
curl -s https://visioninspect-five.vercel.app/api/health                # same API through Vercel's HTTPS proxy
```

If the API doesn't come up, see section 5.

### Admin login for the live site
- Email: `user1@visioninspect.ai`
- The password is random and generated on the VM. **Show it to the user. Don't paste it into commits or docs.**
```bash
ssh -i ~/.ssh/visioninspect_azure azureuser@172.198.69.245 "grep FIRST_ADMIN_PASSWORD ~/visioninspect/.env.production"
```

### Data used in the local project
The live VM holds **3 MVTec categories: `bottle`, `metal_nut` and `screw`**, with their trained detector and classifier.
- If the database is empty, sign in, open **MVTec Dataset**, import `bottle` (test split), open the batch and click **Run inspection**.
- There is no pre-filled production history. Import MVTec AD images or upload your own images to create inspection results.
- The **Line Camera** is a clearly labelled MVTec benchmark simulator, not a claim of live factory data.
- The demo flow is in `docs/DEMO_SCRIPT.md`.

---

## 3. Running locally instead (no cloud credit at all)

Everything is already on the laptop: the Python venv, the 15 trained models in `backend/models/`, and the full MVTec dataset in `data/mvtec_anomaly_detection/` (git-ignored, 5 GB).

```powershell
# Backend (PowerShell), port 8000
Start-Process -WindowStyle Hidden -FilePath "E:\infosysspringinternship\backend\.venv\Scripts\python.exe" `
  -ArgumentList "-m","uvicorn","app.main:app","--port","8000" -WorkingDirectory "E:\infosysspringinternship\backend"

# Frontend (PowerShell), port 5173 (proxies /api to 127.0.0.1:8000)
Start-Process -WindowStyle Hidden -FilePath "cmd.exe" -ArgumentList "/c","npm run dev" -WorkingDirectory "E:\infosysspringinternship\frontend"
```

Then open **http://localhost:5173** and sign in as `user1@visioninspect.ai` / `User1@123`. Those are the local development defaults, from `backend/app/core/config.py`.

The local SQLite database stores uploaded and MVTec inspection records. New results are created by importing or uploading images.

**Notes:**
- Use `127.0.0.1`, not `localhost`, when calling the backend from scripts on this machine. On Windows, `localhost` tries IPv6 first and adds about 2 s to every request.
- The laptop has 8 GB RAM with often only about 1 GB free. Close heavy apps before training or benchmarking.
- Tests: `cd backend && .venv\Scripts\python -m pytest -q`. Expect **125 passed**.

---

## 4. Redeploying changed code

| What changed | Do this |
|---|---|
| Frontend only | In PowerShell: `cd frontend; npx vercel deploy --prod --yes` (needs `vercel login`). Vercel can't auto-deploy from the private GitHub repo, because its GitHub app isn't installed there. |
| Backend, models or data | `bash deploy/azure/deploy.sh` with `LOCATION=indiasouthcentral VM_SIZE=Standard_B2s`. It's **re-runnable**: it starts the existing VM, uploads `git HEAD`, the models and the dataset slice over SSH, then rebuilds the containers. ⚠️ It re-uploads about 500 MB of dataset. |
| Quick backend patch | `scp` the changed file to `azureuser@172.198.69.245:visioninspect/<path>`, then `ssh … "cd ~/visioninspect && sudo docker compose -f docker-compose.prod.yml --env-file .env.production up -d --build backend"` |
| The VM's IP changed (only if the VM was deleted and recreated) | `bash deploy/vercel/configure.sh http://<new-ip>`, then `cd frontend; npx vercel deploy --prod --yes`, then commit `frontend/vercel.json` |

---

## 5. Troubleshooting (things that already happened)

| Symptom | Cause | Fix |
|---|---|---|
| `az vm create` rejected, or a size isn't available | The Azure for Students policy allows only `eastasia`, `malaysiawest`, `uaenorth`, `indiasouthcentral` and `centralindia`, and **every B-series size is blocked in centralindia** | Use `indiasouthcentral` and `Standard_B2s` |
| `MissingSubscriptionRegistration` | Providers not registered | `az provider register -n Microsoft.Compute --wait` (same for `Microsoft.Network`). **Already done.** |
| `Invalid base64-encoded string` while creating the VM | `--generate-ssh-keys` breaks on the Windows user name containing a space | Already fixed: `deploy.sh` uses `~/.ssh/visioninspect_azure` and `--ssh-key-values` |
| `web` container "unhealthy" while the site works | The health check used `localhost`, which resolves to IPv6 in Alpine | Already fixed in `frontend/Dockerfile` (uses `127.0.0.1`) |
| API through Vercel returns errors, but the VM is up | The backend is still starting, or the VM is off | `ssh -i ~/.ssh/visioninspect_azure azureuser@172.198.69.245 "sudo docker ps; sudo docker compose -f ~/visioninspect/docker-compose.prod.yml logs --tail 50 backend"` |
| Readiness shows `detectors: 0` | Models missing on the VM | Re-run `deploy.sh`, which uploads `backend/models` |
| The Chrome extension can't open `http://172.198.69.245` | The extension's site access blocks the bare IP | Use the Vercel HTTPS URL, or test with `curl` |
| `npx …` fails in Git Bash with `ERR_INVALID_ARG_TYPE` | Windows npm quirk | Run it from PowerShell |

---

## 6. Switch OFF after the demo (always do this)

```bash
# 1. Deallocate the VM: compute billing stops, the data and the static IP are kept
az vm deallocate -g visioninspect-rg -n visioninspect-vm

# 2. Make the idle disk cheaper (allowed only while deallocated)
D=$(az vm show -g visioninspect-rg -n visioninspect-vm --query storageProfile.osDisk.name -o tsv)
az disk update -g visioninspect-rg -n "$D" --sku StandardSSD_LRS

# 3. Check
az vm get-instance-view -g visioninspect-rg -n visioninspect-vm --query "instanceView.statuses[?starts_with(code,'PowerState')].displayStatus" -o tsv   # → VM deallocated
```

Then stop the local servers if they're running (PowerShell):
```powershell
foreach ($p in 8000, 5173) { Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force } }
```

**Leave Vercel as it is.** It's free, and the landing page stays online.

### Deleting everything (only when the owner explicitly asks)
`az group delete -n visioninspect-rg`. This **permanently** removes the VM, the disk (database and images) and the static IP, and can't be undone. **Always confirm with the user first.** Afterwards, the Vercel `/api` proxy would point at a dead IP until you redeploy.

---

## 7. Rules for agents
- **Never** run `az login`, `vercel login`, or approve OAuth or device codes yourself. Ask the user, and wait.
- **Never** commit `.env.production`, `frontend/.env.local` (holds a Vercel token), `backend/models/**/*.pt` or `data/`. The `.gitignore` files already cover them.
- **Don't** delete the resource group, the VM, the disk or the public IP without explicit confirmation from the user.
- After any demo, **switch off** (section 6) and tell the user it's off.
- The branch workflow: `main` is the default and holds everything. `milestone-1` to `milestone-4` are kept as a historical record. Don't rewrite them.
- More context: `README.md`, `MILESTONE_1–4.md`, `docs/DEPLOYMENT.md`, `docs/TECHNICAL_DOCUMENTATION.md`.
- Pushing work to the mentor's repository (weekly calendar and procedure) is covered in **`COMMIT.md`**.
