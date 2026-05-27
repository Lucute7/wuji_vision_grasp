#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VISION_DIR="${ROOT}/vision/gendexgrasp"
PYTHON_BIN="${GENDEX_PYTHON:-python}"

cd "${VISION_DIR}"
export PYTHONPATH="${VISION_DIR}/thirdparty/pytorch_kinematics:${VISION_DIR}:${PYTHONPATH:-}"

exec "${PYTHON_BIN}" tools/inf_cvae_single_object.py "$@"
