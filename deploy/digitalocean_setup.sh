#!/usr/bin/env bash
# Deploy (or update) the retinopathy screening pipeline on a fresh Ubuntu 24.04 VM
# (DigitalOcean droplet, Azure VM, or any other Ubuntu server).
#
#   ssh root@<droplet-ip>        # Azure: ssh -i <key>.pem azureuser@<vm-ip>
#   curl -fsSL https://raw.githubusercontent.com/Shumbusho43/MachineLearningPipeLineSummative/main/deploy/digitalocean_setup.sh -o setup.sh
#   sudo bash setup.sh           # or: sudo REPLICAS=3 bash setup.sh
#
# Safe to run again: it pulls the latest code, rebuilds the image and restarts the containers.
# Data, models and the monitoring database live on the droplet's disk, so retrained models survive restarts.
set -euo pipefail

REPO_URL=${REPO_URL:-https://github.com/Shumbusho43/MachineLearningPipeLineSummative.git}
BRANCH=${BRANCH:-main}
APP_DIR=${APP_DIR:-/opt/retina}
REPLICAS=${REPLICAS:-2}          # one per vCPU: 2 on the 4 GB / 2 vCPU droplet
export LB_PORT=${LB_PORT:-80}

log() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }

# 1. System packages: Docker + Compose from Ubuntu's own repositories, and a firewall.
if ! command -v docker >/dev/null || ! docker compose version >/dev/null 2>&1; then
  log "Installing Docker"
  apt-get update -y
  DEBIAN_FRONTEND=noninteractive apt-get install -y docker.io docker-compose-v2 git curl ufw
  systemctl enable --now docker
fi

# 2. Swap: TensorFlow briefly needs extra memory while building the image and retraining.
if ! swapon --show | grep -q /swapfile; then
  log "Adding a 2 GB swap file"
  fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
  grep -q '/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

# 3. Firewall: only SSH and HTTP.
log "Configuring the firewall (SSH + HTTP)"
ufw allow OpenSSH >/dev/null
ufw allow "${LB_PORT}/tcp" >/dev/null
ufw --force enable >/dev/null

# 4. Code.
if [ -d "$APP_DIR/.git" ]; then
  log "Updating code in $APP_DIR"
  git -C "$APP_DIR" fetch --quiet origin "$BRANCH"
  git -C "$APP_DIR" checkout --quiet "$BRANCH"
  git -C "$APP_DIR" pull --quiet --ff-only origin "$BRANCH"
else
  log "Cloning $REPO_URL"
  git clone --quiet --branch "$BRANCH" "$REPO_URL" "$APP_DIR"
fi
cd "$APP_DIR"

# 5. Image.
log "Building the API image (first time: ~5 minutes)"
docker compose build api

# 6. Data acquisition, run inside the image (no Python needed on the droplet). Only the first time.
if [ ! -d data/train/DR ] || [ -z "$(ls -A data/train/DR 2>/dev/null)" ]; then
  log "Downloading APTOS 2019 and building the train/test split (~2 minutes)"
  docker compose run --rm --no-deps api python -m src.data_acquisition
fi

# 7. Start N replicas, wait until every one has loaded the model, then (re)start nginx so it sees them all.
log "Starting $REPLICAS API replica(s) behind nginx"
docker compose up -d --scale api="$REPLICAS"
for _ in $(seq 1 60); do
  healthy=$(docker compose ps api --format '{{.Health}}' | grep -c '^healthy$' || true)
  [ "$healthy" -ge "$REPLICAS" ] && break
  sleep 5
done
docker compose restart lb >/dev/null
sleep 3

IP=$(curl -fsS --max-time 3 http://169.254.169.254/metadata/v1/interfaces/public/0/ipv4/address 2>/dev/null || true)  # DigitalOcean
[ -n "$IP" ] || IP=$(curl -fsS --max-time 3 -H Metadata:true \
  "http://169.254.169.254/metadata/instance/network/interface/0/ipv4/ipAddress/0/publicIpAddress?api-version=2021-02-01&format=text" \
  2>/dev/null || true)  # Azure
[ -n "$IP" ] || IP="<this-server's-public-IP>"
if curl -fsS "http://localhost:${LB_PORT}/health" >/dev/null; then
  log "Done. Dashboard: http://${IP}$( [ "$LB_PORT" = 80 ] || echo ":$LB_PORT" )/   API docs: /docs"
else
  log "The API did not answer yet. Check:  cd $APP_DIR && docker compose ps && docker compose logs --tail 50 api"
  exit 1
fi
