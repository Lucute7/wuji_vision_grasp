#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VISION_DIR="${ROOT}/vision/gendexgrasp"
ENV_NAME="${GENDEX_ENV_NAME:-gendexgrasp}"

if ! command -v conda >/dev/null 2>&1; then
    echo "conda was not found. Install Miniconda/Anaconda or load conda before running this script." >&2
    exit 1
fi

eval "$(conda shell.bash hook)"

if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    conda env update -n "${ENV_NAME}" -f "${VISION_DIR}/environment.yml" --prune
else
    conda env create -n "${ENV_NAME}" -f "${VISION_DIR}/environment.yml"
fi

conda activate "${ENV_NAME}"
python -m pip install -e "${VISION_DIR}/thirdparty/pytorch_kinematics"

echo "GenDexGrasp environment is ready: ${ENV_NAME}"
echo "Activate it with: conda activate ${ENV_NAME}"
