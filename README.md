# VisionInspect AI

Manufacturing image inspection with product classification, anomaly scoring,
segmentation, and reviewable inspection history.

![Inspection upload and history](docs/images/inspection-history.png)

## Model coverage

The supplied weights support 15 product categories:

- **PASS-PROD / PASS-MIN (12):** bottle, capsule, carpet, hazelnut, leather,
  metal nut, pill, screw, tile, toothbrush, wood, zipper.
- **HOLD (3):** cable, grid, transistor. These models can run, but their results
  are flagged for manual review.

Each product has its own inspection model. The product classifier matches an
image against the supported categories; a low-confidence or out-of-scope image
is not automatically inspected. The user can choose a supported category
manually, but should verify the result.

The inspection models combine segmentation and anomaly scoring, and are
intended to flag defect patterns beyond a fixed list of defect names on
supported products. This does not mean that unsupported product categories are
recognized or that every unseen defect will be detected.

## Authentication and API

- Register at `POST /register`; sign in at `POST /login` using OAuth2 form
  fields (`username` and `password`).
- Protected requests use `Authorization: Bearer <access_token>`.
- JWTs are signed with HS256 and have a UTC expiration. The default lifetime is
  1440 minutes; configure a different positive integer with
  `ACCESS_TOKEN_EXPIRE_MINUTES`. Login and registration return `expires_in`
  (seconds).
- Set `VISIONINSPECT_SECRET_KEY` to a persistent secret. Development otherwise
  uses a temporary key, so tokens stop working after an API restart.

Main endpoints:

| Endpoint | Purpose |
|---|---|
| `GET /products` | List supported categories and model statuses |
| `POST /classify` | Match an image to a supported category |
| `POST /upload-image` | Save an image and create an inspection record |
| `POST /predict/{inspection_id}` | Run the selected product inspection |
| `GET /inspections` | List the signed-in user's inspection history |
| `GET /dashboard` | Return the signed-in user's summary |

Each accepted upload is saved under a generated unique filename and recorded
as a separate inspection for the signed-in user. A record whose prediction
does not complete remains `uploaded` and has no product category yet.

## Run locally (Windows PowerShell)

Model checkpoints must be present in `backend/models/`. The `.pt` files are
tracked with Git LFS; use `git lfs pull` after cloning if the files are missing
or are only small pointer files.

Start the API:

```powershell
Set-Location backend
py -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install -r requirements.txt
$env:VISIONINSPECT_SECRET_KEY = [guid]::NewGuid().ToString("N") + [guid]::NewGuid().ToString("N")
& '.\.venv\Scripts\python.exe' -m uvicorn main:app --reload --port 8001
```

In another terminal, start the frontend:

```powershell
Set-Location frontend
npm ci
npm run dev
```

Open `http://localhost:3001`. The API documentation is at
`http://localhost:8001/docs`. Set `VITE_API_URL` if the API is hosted at a
different address.

Run the backend authentication tests from `backend/`:

```powershell
& '.\.venv\Scripts\python.exe' -m unittest discover -s tests -v
```
