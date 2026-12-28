#!/usr/bin/env bash
# Deploy VisionInspect AI to an Azure VM with the Azure CLI (works with Azure for Students).
#
# Prerequisites: an active subscription and `az login` (you do this yourself — it opens a browser).
#
#   bash deploy/azure/deploy.sh
#   LOCATION=southindia VM_SIZE=Standard_B2ms DATA_CATEGORIES="bottle screw" bash deploy/azure/deploy.sh
#
# The repository is private, so the code is uploaded from this machine (git archive of HEAD)
# instead of being cloned on the VM. Trained models are uploaded too, plus a small slice of the
# MVTec dataset (DATA_CATEGORIES) so dataset import and the line camera work in the demo.
#
# Cost: Standard_B2s (2 vCPU, 4 GB) ≈ US$30/month while running — about 3 months on the $100 student
# credit. STOP it between demos (disk only, a few cents a day):
#   az vm deallocate -g visioninspect-rg -n visioninspect-vm      ·  start again: az vm start …
# Delete everything:  az group delete -n visioninspect-rg
set -euo pipefail

RG="${RG:-visioninspect-rg}"
LOCATION="${LOCATION:-centralindia}"
VM="${VM:-visioninspect-vm}"
VM_SIZE="${VM_SIZE:-Standard_B2s}"
ADMIN_USER="${ADMIN_USER:-azureuser}"
DATA_CATEGORIES="${DATA_CATEGORIES:-bottle metal_nut screw}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
KEY="${SSH_KEY:-$HOME/.ssh/visioninspect_azure}"
# Own key + pass its *contents* to Azure: avoids `--generate-ssh-keys` path bugs (e.g. spaces in the Windows user name)
if [ ! -f "$KEY" ]; then mkdir -p "$(dirname "$KEY")" && ssh-keygen -q -t rsa -b 4096 -N "" -C visioninspect -f "$KEY"; fi
SSH=(ssh -i "$KEY" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30)
SCP=(scp -i "$KEY" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30)

az account show >/dev/null 2>&1 || { echo "Run 'az login' first."; exit 1; }
echo "Subscription: $(az account show --query name -o tsv)"

echo "==> Resource group $RG ($LOCATION)"
az group create -n "$RG" -l "$LOCATION" -o none

if az vm show -g "$RG" -n "$VM" >/dev/null 2>&1; then
  echo "==> VM $VM already exists — starting it and updating the code"
  az vm start -g "$RG" -n "$VM" -o none
else
  echo "==> VM $VM ($VM_SIZE, Ubuntu 24.04, 64 GB disk)"
  az vm create -g "$RG" -n "$VM" --image Ubuntu2404 --size "$VM_SIZE" \
    --admin-username "$ADMIN_USER" --ssh-key-values "$(cat "$KEY.pub")" --public-ip-sku Standard \
    --os-disk-size-gb 64 -o none
  az vm open-port -g "$RG" -n "$VM" --port 80 --priority 1010 -o none
fi
IP="$(az vm show -d -g "$RG" -n "$VM" --query publicIps -o tsv)"
echo "    Public IP: $IP"
for i in $(seq 1 30); do "${SSH[@]}" -o ConnectTimeout=10 "$ADMIN_USER@$IP" true 2>/dev/null && break; sleep 10; done

echo "==> Uploading code (git HEAD), trained models and dataset slice: $DATA_CATEGORIES"
TMP="$(mktemp -d)"
git -C "$ROOT" archive --format=tar.gz -o "$TMP/code.tgz" HEAD
tar -C "$ROOT/backend" -czf "$TMP/models.tgz" --exclude='*.log' models
DATA_ARGS=()
for c in $DATA_CATEGORIES; do [ -d "$ROOT/data/mvtec_anomaly_detection/$c" ] && DATA_ARGS+=("mvtec_anomaly_detection/$c"); done
[ ${#DATA_ARGS[@]} -gt 0 ] && tar -C "$ROOT/data" -czf "$TMP/data.tgz" "${DATA_ARGS[@]}"
"${SCP[@]}" "$TMP"/*.tgz "$ADMIN_USER@$IP:/tmp/"
rm -rf "$TMP"
"${SSH[@]}" "$ADMIN_USER@$IP" 'set -e; mkdir -p ~/visioninspect/backend ~/visioninspect/data
  tar -xzf /tmp/code.tgz -C ~/visioninspect
  tar -xzf /tmp/models.tgz -C ~/visioninspect/backend
  [ -f /tmp/data.tgz ] && tar -xzf /tmp/data.tgz -C ~/visioninspect/data || true
  rm -f /tmp/*.tgz'

echo "==> Installing Docker and starting the stack (first build ≈ 10 min)"
"${SSH[@]}" "$ADMIN_USER@$IP" 'cd ~/visioninspect && SKIP_CLONE=1 bash deploy/vm/setup.sh'

echo
echo "Deployed:  http://$IP/"
echo "Admin password:  ssh -i \"$KEY\" $ADMIN_USER@$IP 'grep FIRST_ADMIN_PASSWORD ~/visioninspect/.env.production'"
echo "Stop between demos:  az vm deallocate -g $RG -n $VM"
