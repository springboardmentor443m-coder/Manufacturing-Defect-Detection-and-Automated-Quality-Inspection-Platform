#!/usr/bin/env bash
# Point the Vercel-hosted frontend at the backend and write frontend/vercel.json.
#
#   bash deploy/vercel/configure.sh http://<azure-vm-ip>
#   cd frontend && npx vercel deploy --prod
#
# Vercel proxies /api/* to the backend server-side, so the browser sees one HTTPS origin
# (no CORS, no mixed-content warnings) and the landing page stays up even when the VM is stopped.
set -euo pipefail
BACKEND="${1:?usage: configure.sh http://<backend-host>}"
BACKEND="${BACKEND%/}"
cat > "$(dirname "$0")/../../frontend/vercel.json" <<JSON
{
  "\$schema": "https://openapi.vercel.sh/vercel.json",
  "framework": "vite",
  "buildCommand": "npm run build",
  "outputDirectory": "dist",
  "rewrites": [
    { "source": "/api/:path*", "destination": "${BACKEND}/api/:path*" },
    { "source": "/((?!assets/).*)", "destination": "/index.html" }
  ],
  "headers": [
    { "source": "/assets/(.*)", "headers": [{ "key": "Cache-Control", "value": "public, max-age=31536000, immutable" }] }
  ]
}
JSON
echo "wrote frontend/vercel.json → /api proxied to ${BACKEND}"
