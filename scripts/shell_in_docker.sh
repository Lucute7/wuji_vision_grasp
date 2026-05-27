#!/usr/bin/env bash
set -euo pipefail

CONTAINER=${CONTAINER:-isaac-lab}
CONTAINER_WS=${CONTAINER_WS:-/workspace/lkw_grasp}
if [[ $# -eq 0 ]]; then
  echo "Usage: ./scripts/shell_in_docker.sh <command> [args...]" >&2
  exit 2
fi

docker exec "$CONTAINER" bash -lc '
  CONTAINER_WS="$1"
  shift
  cd "${CONTAINER_WS}"
  export PYTHONPATH="${CONTAINER_WS}/source/lkw_grasp:${PYTHONPATH:-}"
  export WUJI_ASSET_ROOT="${CONTAINER_WS}/source/lkw_grasp/lkw_grasp/assets"
  "$@"
' bash "$CONTAINER_WS" "$@"
