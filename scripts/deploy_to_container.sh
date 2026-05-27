#!/usr/bin/env bash
set -euo pipefail

CONTAINER=${CONTAINER:-isaac-lab}
HOST_WS=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CONTAINER_WS=${CONTAINER_WS:-/workspace/lkw_grasp}

mkdir -p "$HOST_WS/codex_logs"
{
  echo "Deploying $HOST_WS -> $CONTAINER:$CONTAINER_WS"
  tar \
    --exclude='./.git' \
    --exclude='./codex_logs' \
    --exclude='./logs' \
    --exclude='./outputs' \
    --exclude='./__pycache__' \
    -C "$HOST_WS" -cf - . \
    | docker exec -i "$CONTAINER" bash -lc "rm -rf '$CONTAINER_WS' && mkdir -p '$CONTAINER_WS' && tar -xf - -C '$CONTAINER_WS'"
  echo "Done."
} 2>&1 | tee "$HOST_WS/codex_logs/deploy_last_run.log"
