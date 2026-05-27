#!/usr/bin/env bash
set -euo pipefail

CONTAINER=${CONTAINER:-isaac-lab}
CONTAINER_WS=${CONTAINER_WS:-/workspace/lkw_grasp}
TASK=${TASK:-Lkw-Wuji-Visual-Grasp-Direct-v0}
HOST_WS=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

PRIOR_SET=${WUJI_GRASP_QTRA_PRIOR_SET:-}
HOST_QTRA_PRIOR_DIR=${WUJI_GRASP_QTRA_PRIOR_DIR:-}
QTRA_PRIOR_DIR=""
if [[ -n "$PRIOR_SET" ]]; then
  QTRA_PRIOR_DIR="${CONTAINER_WS}/source/lkw_grasp/lkw_grasp/tasks/direct/wuji_visual_grasp/prior_tra/${PRIOR_SET}"
elif [[ -n "$HOST_QTRA_PRIOR_DIR" ]]; then
  if [[ "$HOST_QTRA_PRIOR_DIR" == "$HOST_WS"* ]]; then
    QTRA_PRIOR_DIR="${CONTAINER_WS}${HOST_QTRA_PRIOR_DIR#${HOST_WS}}"
  else
    QTRA_PRIOR_DIR="$HOST_QTRA_PRIOR_DIR"
  fi
fi

mkdir -p "$HOST_WS/codex_logs"
"$HOST_WS/scripts/deploy_to_container.sh"

{
  docker exec "$CONTAINER" bash -lc '
    CONTAINER_WS="$1"
    TASK="$2"
    QTRA_PRIOR_DIR="$3"
    shift 3
    cd /workspace/isaaclab
    export PYTHONPATH="${CONTAINER_WS}/source/lkw_grasp:${PYTHONPATH:-}"
    export WUJI_ASSET_ROOT="${CONTAINER_WS}/source/lkw_grasp/lkw_grasp/assets"
    if [[ -n "$QTRA_PRIOR_DIR" ]]; then
      export WUJI_GRASP_QTRA_PRIOR_DIR="$QTRA_PRIOR_DIR"
    fi
    ./isaaclab.sh -p "${CONTAINER_WS}/scripts/rsl_rl/train.py" --task "${TASK}" "$@"
  ' bash "$CONTAINER_WS" "$TASK" "$QTRA_PRIOR_DIR" "$@"
} 2>&1 | tee "$HOST_WS/codex_logs/train_last_run.log"
