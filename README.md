# Manufacturing Defect Detection and Automated Quality Inspection Platform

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
git clone https://github.com/springboardmentor443m-coder/Manufacturing-Defect-Detection-and-Automated-Quality-Inspection-Platform.git

cd Manufacturing-Defect-Detection-and-Automated-Quality-Inspection-Platform

git checkout -b your-name

git add .
git commit -m "Describe your change here"
git push origin your-name
```

**Option B — GitHub UI upload**

1. Go to the repository on GitHub.
2. Switch the branch dropdown from `main` to your own branch.
3. Use **Add file → Upload files** to upload your code.
4. Commit directly to your branch, not `main`.

### 3. Rules

- Do not push or upload code directly to `main`.
- Do not push code to another intern's branch.
- Only push/upload code to your own branch.
- Keep uploading/pushing your code to your branch regularly.
- No pull requests are required.

### 4. Summary

| Action | Allowed? |
|---|---|
| Push to `main` directly | No |
| Create your own branch from `main` | Yes |
| Push/upload code to your own branch | Yes |
| Push/upload code to someone else's branch | No |
| Open a Pull Request | Not required |

---

# VisionInspect AI

## AI-Powered Manufacturing Defect Detection and Automated Quality Inspection

VisionInspect AI is a computer-vision-based quality inspection application designed to identify manufacturing defects in product images and support automated inspection workflows.

### Features

- AI-based visual defect inspection.
- Supports Bottle, Metal Nut and Tile categories.
- U-Net-based defect segmentation.
- PatchCore-based anomaly detection.
- FastAPI backend for inspection requests.
- Image-based inspection results.
- Human review workflow for inspection decisions.
- Docker-based application deployment.

### Technology Stack

- Python
- FastAPI
- PyTorch
- U-Net
- PatchCore
- Anomalib
- NumPy
- Docker

### Project Structure

```text
VisionInspectAI/
│
├── app/
│   ├── main.py
│   ├── static/
│   └── templates/
│
├── models/
│
├── data/
│
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── .dockerignore
```

### Supported Product Categories

- Bottle
- Metal Nut
- Tile

### Running the Application

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the FastAPI server:

```bash
uvicorn app.main:app --reload
```

Open the application:

```text
http://localhost:8000
```

### Docker Deployment

Build and run using Docker Compose:

```bash
docker compose up --build
```

### Author

**VisionInspect AI — Manufacturing Defect Detection and Automated Quality Inspection Platform**

