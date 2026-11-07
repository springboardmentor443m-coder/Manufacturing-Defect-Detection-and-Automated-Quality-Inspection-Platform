"""Export the API as a Postman collection (v2.1) generated from the FastAPI OpenAPI schema.

    python scripts/gen_postman.py

Writes docs/postman/:
  VisionInspect_AI.postman_collection.json   every endpoint, grouped by tag, with example bodies
  VisionInspect_AI.local.postman_environment.json   baseUrl http://127.0.0.1:8000 (dev admin credentials)
  VisionInspect_AI.live.postman_environment.json    baseUrl https://visioninspect-five.vercel.app (fill in the password)

Usage in Postman: Import the three files → pick an environment → run "Auth / Login" first:
its test script stores the JWT in the collection variable {{token}}, which every other request uses.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.main import app  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "postman"
SCHEMA = "https://schema.getpostman.com/json/collection/v2.1.0/collection.json"

# Friendly example values for well-known fields
EXAMPLES = {
    "email": "engineer@factory.com", "full_name": "Quality Engineer", "password": "Engineer@123", "role": "quality_engineer",
    "category": "bottle", "product_category": "bottle", "split": "test", "limit": 20, "count": 8, "defect_ratio": 0.3,
    "station": "Line-1 / Cam-A", "auto_inspect": True, "decision": "pass", "note": "Checked under magnifier",
}
PATH_EXAMPLES = {"batch_id": "2", "image_id": "1", "user_id": "2", "category": "bottle"}


def resolve(spec, node):
    while isinstance(node, dict) and "$ref" in node:
        node = spec["components"]["schemas"][node["$ref"].split("/")[-1]]
    return node


def example(spec, node, name=None, depth=0):
    node = resolve(spec, node or {})
    if depth > 4:
        return None
    if name in EXAMPLES:
        return EXAMPLES[name]
    if "default" in node and node["default"] is not None:
        return node["default"]
    if "enum" in node:
        return node["enum"][0]
    if "anyOf" in node:
        options = [o for o in node["anyOf"] if resolve(spec, o).get("type") != "null"]
        return example(spec, options[0], name, depth + 1) if options else None
    t = node.get("type")
    if t == "object" or "properties" in node:
        return {k: example(spec, v, k, depth + 1) for k, v in node.get("properties", {}).items()}
    if t == "array":
        return [example(spec, node.get("items", {}), name, depth + 1)]
    return {"integer": 1, "number": 0.5, "boolean": True, "string": "string"}.get(t, "string")


def build_request(spec, path, method, op):
    pm_path = re.sub(r"\{(\w+)\}", r":\1", path).lstrip("/").split("/")
    params = op.get("parameters", [])
    url = {
        "raw": "{{baseUrl}}/" + "/".join(pm_path),
        "host": ["{{baseUrl}}"],
        "path": pm_path,
        "variable": [{"key": p["name"], "value": PATH_EXAMPLES.get(p["name"], "1")} for p in params if p["in"] == "path"],
        "query": [{"key": p["name"], "value": str(example(spec, p.get("schema"), p["name"]) or ""),
                   "disabled": not p.get("required", False)} for p in params if p["in"] == "query"],
    }
    req = {"method": method.upper(), "header": [], "url": url, "description": (op.get("description") or op.get("summary") or "").strip()}
    content = op.get("requestBody", {}).get("content", {})
    if "application/json" in content:
        req["header"].append({"key": "Content-Type", "value": "application/json"})
        req["body"] = {"mode": "raw", "raw": json.dumps(example(spec, content["application/json"]["schema"]), indent=2),
                       "options": {"raw": {"language": "json"}}}
    elif "application/x-www-form-urlencoded" in content:
        req["body"] = {"mode": "urlencoded", "urlencoded": [
            {"key": "username", "value": "{{email}}"}, {"key": "password", "value": "{{password}}"}]}
    elif "multipart/form-data" in content:
        props = resolve(spec, content["multipart/form-data"]["schema"]).get("properties", {})
        fields = []
        for k, v in props.items():
            v = resolve(spec, v)
            if v.get("type") == "array" or v.get("format") == "binary":
                fields.append({"key": k, "type": "file", "src": [], "description": "Choose one or more product images"})
            else:
                fields.append({"key": k, "value": str(EXAMPLES.get(k, "")), "type": "text"})
        req["body"] = {"mode": "formdata", "formdata": fields}
    return req


def main():
    spec = app.openapi()
    folders = {}
    for path, methods in spec["paths"].items():
        for method, op in methods.items():
            tag = (op.get("tags") or ["other"])[0]
            item = {"name": op.get("summary") or f"{method.upper()} {path}", "request": build_request(spec, path, method, op)}
            if path == "/api/auth/login":
                item["name"] = "Login (run first: stores the token)"
                item["request"]["auth"] = {"type": "noauth"}
                item["event"] = [{"listen": "test", "script": {"type": "text/javascript", "exec": [
                    "pm.test('logged in', () => pm.response.to.have.status(200));",
                    "pm.collectionVariables.set('token', pm.response.json().access_token);"]}}]
            if path.startswith("/api/health"):
                item["request"]["auth"] = {"type": "noauth"}
            folders.setdefault(tag, []).append(item)
    order = ["auth", "health", "users", "inspection", "dataset", "processing", "detection", "quality", "dashboard"]
    tags = sorted(folders, key=lambda t: (order.index(t) if t in order else 99, t))
    collection = {
        "info": {"name": "VisionInspect AI API", "schema": SCHEMA,
                 "description": f"Generated from the FastAPI OpenAPI schema (v{app.version}) by backend/scripts/gen_postman.py. "
                                "Pick the local or live environment, run Auth → Login first, then any request."},
        "auth": {"type": "bearer", "bearer": [{"key": "token", "value": "{{token}}", "type": "string"}]},
        "variable": [{"key": "token", "value": ""}],
        "item": [{"name": t.capitalize(), "item": folders[t]} for t in tags],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "VisionInspect_AI.postman_collection.json").write_text(json.dumps(collection, indent=2), encoding="utf-8")
    envs = {
        "local": ("VisionInspect AI: local", "http://127.0.0.1:8000", "admin@visioninspect.ai", "Admin@123"),
        "live": ("VisionInspect AI: live (Vercel + Azure)", "https://visioninspect-five.vercel.app", "admin@visioninspect.ai",
                 "<admin password from the VM, see SETUP.md>"),
    }
    for key, (name, base, email, pw) in envs.items():
        env = {"name": name, "values": [
            {"key": "baseUrl", "value": base, "enabled": True},
            {"key": "email", "value": email, "enabled": True},
            {"key": "password", "value": pw, "enabled": True, "type": "secret"}],
            "_postman_variable_scope": "environment"}
        (OUT / f"VisionInspect_AI.{key}.postman_environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    n = sum(len(v) for v in folders.values())
    print(f"wrote docs/postman/ ({n} requests in {len(folders)} folders)")


if __name__ == "__main__":
    main()
