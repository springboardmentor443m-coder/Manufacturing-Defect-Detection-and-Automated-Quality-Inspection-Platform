#!/usr/bin/env bash
# Deploy VisionInspect AI to an Azure VM with the Azure CLI.
#
# Prerequisites: `az login` (you do this yourself — it opens a browser), an active subscription.
#
#   bash deploy/azure/deploy.sh                      # defaults below
#   LOCATION=centralindia VM_SIZE=Standard_B2ms bash deploy/azure/deploy.sh
#
# Cost note: Standard_B2ms (2 vCPU, 8 GB) is ~US$60/month while running. Stop it with
#   az vm deallocate -g $RG -n $VM     and delete everything with   az group delete -n $RG
set -euo pipefail

RG="${RG:-visioninspect-rg}"
LOCATION="${LOCATION:-centralindia}"
VM="${VM:-visioninspect-vm}"
VM_SIZE="${VM_SIZE:-Standard_B2ms}"     # 8 GB RAM: PyTorch + Postgres + Nginx comfortably
ADMIN_USER="${ADMIN_USER:-azureuser}"
BRANCH="${BRANCH:-main}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"

az account show >/dev/null || { echo "Run 'az login' first."; exit 1; }
echo "Subscription: $(az account show --query name -o tsv)"

echo "==> Resource group $RG ($LOCATION)"
az group create -n "$RG" -l "$LOCATION" -o none

echo "==> VM $VM ($VM_SIZE, Ubuntu 24.04)"
az vm create -g "$RG" -n "$VM" --image Ubuntu2404 --size "$VM_SIZE" \
  --admin-username "$ADMIN_USER" --generate-ssh-keys --public-ip-sku Standard \
  --os-disk-size-gb 64 -o none
az vm open-port -g "$RG" -n "$VM" --port 80 --priority 1010 -o none
IP="$(az vm show -d -g "$RG" -n "$VM" --query publicIps -o tsv)"
echo "    Public IP: $IP"

echo "==> Installing Docker + the app on the VM"
az vm run-command invoke -g "$RG" -n "$VM" --command-id RunShellScript \
  --scripts "sudo -u $ADMIN_USER BRANCH=$BRANCH bash -c 'curl -fsSL https://raw.githubusercontent.com/tanishasharma1827/infosysspringinternship/$BRANCH/deploy/vm/setup.sh | bash'" \
  --query "value[0].message" -o tsv | tail -n 5

echo "==> Uploading trained models (backend/models)"
scp -o StrictHostKeyChecking=accept-new -r "$ROOT/backend/models/"* "$ADMIN_USER@$IP:~/visioninspect/backend/models/"
ssh "$ADMIN_USER@$IP" "cd ~/visioninspect && sudo docker compose -f docker-compose.prod.yml --env-file .env.production restart backend"

echo
echo "Deployed:  http://$IP/"
echo "Admin password:  ssh $ADMIN_USER@$IP 'grep FIRST_ADMIN_PASSWORD ~/visioninspect/.env.production'"
echo "Optional — upload the MVTec dataset for import/camera features (5 GB):"
echo "  rsync -a $ROOT/data/mvtec_anomaly_detection $ADMIN_USER@$IP:~/visioninspect/data/"
