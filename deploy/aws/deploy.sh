#!/usr/bin/env bash
# Deploy VisionInspect AI to an AWS EC2 instance with the AWS CLI.
#
# Prerequisites: `aws configure` (your own access keys), an existing EC2 key pair name in KEY_NAME.
#
#   KEY_NAME=my-key bash deploy/aws/deploy.sh
#
# Cost note: t3.large (2 vCPU, 8 GB) is ~US$60/month while running.
# Stop: aws ec2 stop-instances --instance-ids <id>   ·   Remove: terminate the instance + delete the security group.
set -euo pipefail

REGION="${REGION:-ap-south-1}"
INSTANCE_TYPE="${INSTANCE_TYPE:-t3.large}"
KEY_NAME="${KEY_NAME:?set KEY_NAME to an existing EC2 key pair}"
KEY_FILE="${KEY_FILE:-$HOME/.ssh/$KEY_NAME.pem}"
BRANCH="${BRANCH:-main}"
SG_NAME="${SG_NAME:-visioninspect-sg}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"

AMI="$(aws ssm get-parameter --region "$REGION" \
  --name /aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id --query Parameter.Value --output text)"

echo "==> Security group (HTTP 80 + SSH 22)"
SG_ID="$(aws ec2 describe-security-groups --region "$REGION" --group-names "$SG_NAME" --query 'SecurityGroups[0].GroupId' --output text 2>/dev/null || true)"
if [ -z "$SG_ID" ] || [ "$SG_ID" = "None" ]; then
  SG_ID="$(aws ec2 create-security-group --region "$REGION" --group-name "$SG_NAME" --description "VisionInspect AI" --query GroupId --output text)"
  aws ec2 authorize-security-group-ingress --region "$REGION" --group-id "$SG_ID" --protocol tcp --port 80 --cidr 0.0.0.0/0
  aws ec2 authorize-security-group-ingress --region "$REGION" --group-id "$SG_ID" --protocol tcp --port 22 --cidr 0.0.0.0/0
fi

echo "==> Launching $INSTANCE_TYPE (Ubuntu 24.04, 64 GB disk)"
USER_DATA=$(cat <<EOF
#!/bin/bash
sudo -u ubuntu BRANCH=$BRANCH bash -c 'curl -fsSL https://raw.githubusercontent.com/tanishasharma1827/infosysspringinternship/$BRANCH/deploy/vm/setup.sh | bash'
EOF
)
ID="$(aws ec2 run-instances --region "$REGION" --image-id "$AMI" --instance-type "$INSTANCE_TYPE" \
  --key-name "$KEY_NAME" --security-group-ids "$SG_ID" --user-data "$USER_DATA" \
  --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=64,VolumeType=gp3}' \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=visioninspect}]' \
  --query 'Instances[0].InstanceId' --output text)"
aws ec2 wait instance-running --region "$REGION" --instance-ids "$ID"
IP="$(aws ec2 describe-instances --region "$REGION" --instance-ids "$ID" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)"
echo "    Instance $ID at $IP — first boot installs Docker and builds images (~10 min)."

echo "==> Waiting for the app, then uploading trained models"
until curl -fsS "http://$IP/api/health" >/dev/null 2>&1; do sleep 20; done
scp -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -r "$ROOT/backend/models/"* "ubuntu@$IP:~/visioninspect/backend/models/"
ssh -i "$KEY_FILE" "ubuntu@$IP" "cd ~/visioninspect && sudo docker compose -f docker-compose.prod.yml --env-file .env.production restart backend"

echo
echo "Deployed:  http://$IP/"
echo "Admin password:  ssh -i $KEY_FILE ubuntu@$IP 'grep FIRST_ADMIN_PASSWORD ~/visioninspect/.env.production'"
