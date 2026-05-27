#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

OBJECT_NAME="${GENDEX_OBJECT_NAME:-ycb+water_sldasm_v2_repo_centered}"
DATASET="${GENDEX_DATASET:-SqrtFullRobots}"
DATASET_ID="${GENDEX_DATASET_ID:-sharp_lift_water_sldasm_v2_repo}"
DOMAIN="${GENDEX_DOMAIN:-ood}"
NUM_SAMPLES="${GENDEX_NUM_SAMPLES:-16}"
MAX_ITER="${GENDEX_MAX_ITER:-100}"
NUM_PARTICLES="${GENDEX_NUM_PARTICLES:-32}"
COMMENT="${GENDEX_COMMENT:-water_sldasm_v2}"

"${ROOT}/scripts/gendex_cvae_in_conda.sh" \
    --object_name "${OBJECT_NAME}" \
    --dataset "${DATASET}" \
    --dataset_id "${DATASET_ID}" \
    --domain "${DOMAIN}" \
    --num_samples "${NUM_SAMPLES}"

"${ROOT}/scripts/gendex_grasp_gen_in_conda.sh" \
    --robot_name WUJI \
    --dataset "${DATASET}" \
    --dataset_id "${DATASET_ID}" \
    --domain "${DOMAIN}" \
    --object_id 0 \
    --comment "${COMMENT}" \
    --max_iter "${MAX_ITER}" \
    --num_particles "${NUM_PARTICLES}" \
    "$@"
