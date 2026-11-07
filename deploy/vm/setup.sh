#!/usr/bin/env bash
# Install and start VisionInspect AI on a fresh Ubuntu 22.04/24.04 VM (Azure, AWS EC2, any cloud).
#
#   curl -fsSL https://raw.githubusercontent.com/<you>/infosysspringinternship/main/deploy/vm/setup.sh | bash
#   # or, after cloning:  bash deploy/vm/setup.sh
#   # or, with code already uploaded (private repo):  SKIP_CLONE=1 bash deploy/vm/setup.sh
#
# Afterwards copy the trained models (and optionally the MVTec dataset) from your machine:
#   scp -r backend/models/*  <user>@<vm-ip>:~/visioninspect/backend/models/
#   rsync -a data/mvtec_anomaly_detection <user>@<vm-ip>:~/visioninspect/data/     # optional, 5 GB
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/tanishasharma1827/infosysspringinternship.git}"
BRANCH="${BRANCH:-main}"
APP_DIR="${APP_DIR:-$HOME/visioninspect}"

echo "==> Installing Docker"
if ! command -v docker >/dev/null; then
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker "$USER"
fi

echo "==> Swap (2 GB safety net for small VMs while images build)"
if ! swapon --show | grep -q /swapfile; then
  sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile >/dev/null && sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi

echo "==> Getting the code ($BRANCH)"
if [ "${SKIP_CLONE:-0}" = "1" ]; then
  echo "    using code already uploaded to $APP_DIR (private repo)"
elif [ -d "$APP_DIR/.git" ]; then
  git -C "$APP_DIR" fetch --all && git -C "$APP_DIR" checkout "$BRANCH" && git -C "$APP_DIR" pull
else
  git clone --branch "$BRANCH" "$REPO_URL" "$APP_DIR"
fi
cd "$APP_DIR"
mkdir -p backend/models data

echo "==> Creating .env.production with random secrets (if missing)"
if [ ! -f .env.production ]; then
  gen() { python3 -c "import secrets; print(secrets.token_urlsafe($1))"; }
  ADMIN_PW="$(gen 12)"
  sed -e "s|^POSTGRES_PASSWORD=.*|POSTGRES_PASSWORD=$(gen 24)|" \
      -e "s|^JWT_SECRET=.*|JWT_SECRET=$(gen 48)|" \
      -e "s|^FIRST_ADMIN_PASSWORD=.*|FIRST_ADMIN_PASSWORD=${ADMIN_PW}|" \
      .env.production.example > .env.production
  chmod 600 .env.production
  echo "    Admin password written to .env.production (FIRST_ADMIN_PASSWORD)."
fi

echo "==> Building and starting the stack"
sudo docker compose -f docker-compose.prod.yml --env-file .env.production up -d --build

echo "==> Waiting for the API"
for i in $(seq 1 60); do
  if curl -fsS http://localhost/api/health >/dev/null 2>&1; then break; fi
  sleep 5
done
curl -fsS http://localhost/api/health/ready || true
echo
echo "VisionInspect AI is running on http://$(curl -fsS ifconfig.me 2>/dev/null || hostname -I | awk '{print $1}')/"
echo "Sign in as the admin from .env.production. Copy backend/models/* from your machine to enable detection."
