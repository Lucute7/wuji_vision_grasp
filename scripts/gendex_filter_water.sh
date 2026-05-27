#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VISION_DIR="${ROOT}/vision/gendexgrasp"
PYTHON_BIN="${GENDEX_PYTHON:-python}"

DATASET="${GENDEX_DATASET:-SqrtFullRobots}"
DATASET_ID="${GENDEX_DATASET_ID:-sharp_lift_water_sldasm_v2_repo}"
DOMAIN="${GENDEX_DOMAIN:-ood}"
COMMENT="${GENDEX_COMMENT:-water_sldasm_v2}"
OBJECT_NAME="${GENDEX_OBJECT_NAME:-ycb+water_sldasm_v2_repo_centered}"
TRA_DIR="${GENDEX_TRA_DIR:-logs_gen/${DATASET}-${DATASET_ID}/${DOMAIN}-WUJI-${COMMENT}/align_dist/tra_dir}"
OUTPUT_DIR="${GENDEX_FILTER_OUTPUT:-grasp_db/water_sldasm_v2_filtered}"

cd "${VISION_DIR}"
export PYTHONPATH="${VISION_DIR}/thirdparty/pytorch_kinematics:${VISION_DIR}:${PYTHONPATH:-}"

exec "${PYTHON_BIN}" filter_grasps.py \
    --tra_dirs "${TRA_DIR}" \
    --output "${OUTPUT_DIR}" \
    --object_name "${OBJECT_NAME}" \
    "$@"
