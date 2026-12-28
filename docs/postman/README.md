# Postman collection

These files are generated from the FastAPI OpenAPI schema by `backend/scripts/gen_postman.py`, so they always match the code. Re-run that script after any API change.

| File | What it is |
|---|---|
| `VisionInspect_AI.postman_collection.json` | All **39 endpoints** in 9 folders (Auth, Health, Users, Inspection, Dataset, Processing, Detection, Quality, Dashboard), with example bodies |
| `VisionInspect_AI.local.postman_environment.json` | `baseUrl` = `http://127.0.0.1:8000`, using the dev admin login |
| `VisionInspect_AI.live.postman_environment.json` | `baseUrl` = `https://visioninspect-five.vercel.app`. **Set `password`** to the admin password from the VM (see `SETUP.md`). |

**How to use it**
1. In Postman, choose **Import** and drop in all three files.
2. Pick an environment (top-right).
3. Run **Auth → "Login (run first: stores the token)"**. Its test script saves the JWT into `{{token}}`, and every other request sends it as a Bearer token.
4. Try any request. Path variables (`:batch_id`, `:category`, …) and query parameters are pre-filled with examples; disabled query parameters are optional.

**Verified:** with a local backend running, login stored the token and all 28 GET requests succeeded. The one 404 was expected: the mask request, on an example image that has no ground-truth mask.

Interactive docs are also at `/docs` (Swagger UI) on any running backend.
