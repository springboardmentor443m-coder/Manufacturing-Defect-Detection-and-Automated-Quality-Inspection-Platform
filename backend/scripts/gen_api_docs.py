"""Generate docs/API_REFERENCE.md from the FastAPI OpenAPI schema (so the docs can't drift from the code).

    python scripts/gen_api_docs.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.main import app  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    from app.core import deps as d

    role_of = {id(d.can_manage_users): "admin", id(d.can_inspect): "admin, quality engineer",
               id(d.can_view): "any role", id(d.get_current_user): "any role"}
    spec = app.openapi()
    rows = {}
    for route in app.routes:
        if not hasattr(route, "methods") or not route.path.startswith("/api"):
            continue
        role = "public"
        for dep in route.dependant.dependencies:
            if id(dep.call) in role_of:
                role = role_of[id(dep.call)]
        for m in sorted(route.methods - {"HEAD", "OPTIONS"}):
            op = spec["paths"].get(route.path, {}).get(m.lower(), {})
            tag = (op.get("tags") or ["other"])[0]
            summary = (op.get("description") or op.get("summary") or "").strip().split("\n")[0]
            params = [p["name"] for p in op.get("parameters", []) if p.get("in") == "query"]
            rows.setdefault(tag, []).append((m, route.path, role, summary, params))

    L = ["# VisionInspect AI: API Reference", "",
         f"Generated from the OpenAPI schema by `backend/scripts/gen_api_docs.py`. Version {app.version}.",
         "",
         "The interactive docs (Swagger UI) are at `/docs` on a running backend, and the raw schema is at `/openapi.json`.",
         "",
         "**Authentication:** `POST /api/auth/login` (form fields `username` = email and `password`) returns a JWT.",
         "Send it as `Authorization: Bearer <token>`. Roles are **admin**, **quality engineer** and **factory supervisor**.",
         ""]
    for tag in sorted(rows):
        L += [f"## {tag.capitalize()}", "", "| Method | Path | Access | Query params | Description |", "|---|---|---|---|---|"]
        for m, path, role, summary, params in sorted(rows[tag], key=lambda r: (r[1], r[0])):
            L.append(f"| `{m}` | `{path}` | {role} | {', '.join(f'`{p}`' for p in params) or '—'} | {summary.replace('|', '/')} |")
        L.append("")
    (ROOT / "docs" / "API_REFERENCE.md").write_text("\n".join(L), encoding="utf-8")
    print(f"wrote docs/API_REFERENCE.md ({sum(len(v) for v in rows.values())} endpoints)")


if __name__ == "__main__":
    main()
