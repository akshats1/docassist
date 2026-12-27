#!/usr/bin/env bash
# One-time setup of a fresh Ubuntu EC2 instance: Docker + compose, 2 GB swap, app folder.
# Run on the server as the default "ubuntu" user:   bash setup-ec2.sh
set -euo pipefail

# 1. Docker Engine + compose plugin (Ubuntu's packages, same as the dev laptop)
sudo apt-get update -q
sudo DEBIAN_FRONTEND=noninteractive apt-get install -yq docker.io docker-compose-v2
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER" # run docker without sudo (takes effect at next login)

# 2. Swap: a safety net so a memory spike slows the 2 GB instance down instead of killing a container
if ! swapon --show | grep -q /swapfile; then
  sudo fallocate -l 2G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile >/dev/null
  sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi

# 3. App folder: the deploy workflow copies docker-compose.prod.yml, Caddyfile and deploy.sh here.
#    .env (secrets) and deploy.env are created once by hand and never overwritten by deploys.
mkdir -p ~/docassist
echo "Done. Log out and back in once so the docker group applies."
