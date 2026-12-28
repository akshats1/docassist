#!/usr/bin/env bash
# Deploy one image tag (a commit SHA, or "latest"): pull, restart what changed, wait until healthy, tidy up.
# Runs on the server; the deploy workflow calls it over SSH. Rollback = run it with an older SHA.
#   ./deploy.sh 4b3d78e9...     or     ./deploy.sh latest
set -euo pipefail
cd "$(dirname "$0")"

TAG="${1:?usage: deploy.sh <image-tag>}"
[[ "$TAG" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "invalid image tag: $TAG" >&2; exit 1; }

# Remember the deployed tag, so a reboot or a manual `up` keeps running the same version
touch deploy.env
if grep -q '^IMAGE_TAG=' deploy.env; then
  sed -i "s/^IMAGE_TAG=.*/IMAGE_TAG=$TAG/" deploy.env
else
  echo "IMAGE_TAG=$TAG" >>deploy.env
fi

compose() { docker compose --env-file deploy.env -f docker-compose.prod.yml "$@"; }
compose pull --quiet
compose up -d --remove-orphans --wait --wait-timeout 180 # fails if the backend never becomes healthy
# Caddy reads its Caddyfile only at start: reload it so config changes apply (graceful; an invalid file fails here)
compose exec -T caddy caddy reload --config /etc/caddy/Caddyfile --adapter caddyfile
docker image prune -af >/dev/null                         # drop images no container uses, incl. old versions (GHCR keeps them for rollbacks)
compose ps --format 'table {{.Service}}\t{{.Image}}\t{{.Status}}'
