# Manufacturing-Defect-Detection-and-Automated-Quality-Inspection-Platform
## Contributing Guidelines (For Interns / Collaborators)

All interns added as collaborators to this repository must follow the branch workflow below. **Direct commits or pushes to the `main` branch are not allowed.**

> Note: `main` only contains the `LICENSE` and `README.md` — it is not used for active development. There is no need to pull the latest `main` into your branch at any point.

### 1. Branch Naming

- Every intern must create their own branch off `main`, named after themselves.
- Suggested naming convention: `firstname-lastname` (all lowercase, hyphen-separated).
  - Example: `john-doe`, `aisha-khan`

### 2. How to Create Your Branch

**Option A — Clone and push (recommended)**

```bash
# Clone the repository
git clone https://github.com/springboardmentor443m-coder/Manufacturing-Defect-Detection-and-Automated-Quality-Inspection-Platform.git

# Move into the project folder
cd Manufacturing-Defect-Detection-and-Automated-Quality-Inspection-Platform

# Create and switch to your own branch (off main)
git checkout -b your-name

# ... make your changes ...

# Stage, commit, and push your changes to YOUR branch only
git add .
git commit -m "Describe your change here"
git push origin your-name
```

**Option B — GitHub UI upload (not recommended for this app)**

1. Go to the repository on GitHub.
2. Switch the branch dropdown from `main` to your own branch (create it first via **Branch: main → View all branches → New branch**, named after yourself).
3. Once on your branch, use **Add file → Upload files** to upload your code.
4. Commit directly to your branch (not `main`).

> This app's 16 model checkpoints must be committed with Git LFS. The GitHub
> web upload flow does not run the required local LFS staging commands, so use
> the Git command-line workflow in “Push the working project to your branch”
> below to ensure clones receive usable model weights.

### 3. Rules

- ❌ Do **not** push or upload code directly to `main`.
- ❌ Do **not** push code to another intern's branch.
- ✅ Only push/upload code to the branch that carries your own name.
- Keep uploading/pushing your code to your branch regularly as you make progress. No pull requests are required — your branch itself is the deliverable.

### 4. Summary

| Action | Allowed? |
|---|---|
| Push to `main` directly | ❌ No |
| Create your own branch from `main` | ✅ Yes |
| Push/upload code to your own branch | ✅ Yes |
| Push/upload code to someone else's branch | ❌ No |
| Open a Pull Request | Not required |

## Run VisionInspect locally

The backend uses the supplied product classifier and per-product segmentation
weights. The 16 checkpoint files total about 351 MB. They must be included in
your branch with Git LFS or a fresh clone will not be able to run inspections.
The repository tracks `backend/models/*.pt` with Git LFS; the LFS attributes
are committed in `.gitattributes`. Install Git LFS before cloning, and verify
your GitHub LFS storage and bandwidth quota can hold the checkpoints.

If Git LFS is not available for your repository, copy `classifier.pt` and the
15 per-product `.pt` files into `backend/models/` after cloning. Do not commit
the raw checkpoint files directly to Git; GitHub rejects individual files over
100 MB and large model files make normal Git clones unnecessarily heavy.

Use Node.js 20.19+ (or 22.12+) for the frontend. In PowerShell, start the API:

```powershell
Set-Location 'backend'
py -m venv C:\venvs\visioninspect
& 'C:\venvs\visioninspect\Scripts\python.exe' -m pip install -r requirements.txt
$env:VISIONINSPECT_SECRET_KEY = [guid]::NewGuid().ToString("N") + [guid]::NewGuid().ToString("N")
& 'C:\venvs\visioninspect\Scripts\python.exe' -m uvicorn main:app --reload --port 8001
```

In a second terminal, start the web app:

```powershell
cd frontend
npm ci
npm run dev
```

Open `http://localhost:3001`, register an account, and sign in. The API docs
are available at `http://localhost:8001/docs`. The development
JWT key above is temporary; set a persistent `VISIONINSPECT_SECRET_KEY` before
restarting the API if tokens must survive restarts. Production requires that
environment variable. Registration creates a standard QA account; privileged
roles cannot be selected in the public registration form.

The authenticated API includes `GET /products`, `POST /classify`,
`POST /upload-image`, and `POST /predict/{inspection_id}`. Requests after login
use `Authorization: Bearer <access_token>`. Product classification runs
automatically during prediction, and a product can be selected manually if the
classifier's similarity score is below its trained threshold. Models marked
`HOLD` remain available but require manual review.

### Push the working project to your branch

The shared `main` branch is only a starting point. Clone or switch to your own
active development branch, not `main`. Install Git LFS **before** cloning so the
checkpoint files download as real model weights instead of small LFS pointer
files:

```powershell
git lfs install
git clone --branch your-name https://github.com/springboardmentor443m-coder/Manufacturing-Defect-Detection-and-Automated-Quality-Inspection-Platform.git
cd Manufacturing-Defect-Detection-and-Automated-Quality-Inspection-Platform
git lfs pull
```

If you are working from a separate folder instead of the clone above, first
copy the updated project files (`backend/`, `frontend/`, `README.md`,
`.gitignore`, and `.gitattributes`) into the cloned branch working copy. Confirm
that all 16 checkpoint files are present in `backend/models/`; copy the `.pt`
files into that directory if necessary. Stage and push the changes to your own
branch:

```powershell
git lfs track "backend/models/*.pt"
git add .gitattributes .gitignore backend
git add README.md frontend
git status
git commit -m "Add working defect inspection app"
git push origin your-name
```

For each new clone, run `git lfs pull` if the checkpoint files are missing or
are only a few bytes (LFS pointer files). After pulling, follow the local run
steps above; the API will fail at startup with the missing checkpoint names if
any of the required models were not included.
