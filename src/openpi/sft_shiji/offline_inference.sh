#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
OPENPI_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
WORKSPACE_ROOT="$(cd -- "${OPENPI_ROOT}/.." && pwd)"

UV_BIN="${UV_BIN:-${WORKSPACE_ROOT}/.local/bin/uv}"
DATA_ROOT="${DATA_ROOT:-${OPENPI_ROOT}/src/openpi/total_data/2026-08-05-06-command-delta-image-indexed-v3}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-${OPENPI_ROOT}/asset_pi05_base/pytorch}"
RUN_DIR="${RUN_DIR:-${SCRIPT_DIR}/outputotal/aug05-06-image-indexed-v3-zonly-20260825-164341}"
ADAPTER="${ADAPTER:-${RUN_DIR}/best_physical/adapter_model.safetensors}"
NORM_STATS="${NORM_STATS:-${RUN_DIR}/assets/real_robot/norm_stats.json}"
GPU_ID="${GPU_ID:-0}"
DIFFUSION_STEPS="${DIFFUSION_STEPS:-10}"
FPS="${FPS:-20}"

HDF5_INPUT="${1:-${DATA_ROOT}}"
if (($# > 0)); then
  shift
fi
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_DIR}/inference/best_physical/$(date +%Y%m%d-%H%M%S)}"

if [[ ! -x "${UV_BIN}" ]]; then
  echo "error: uv is not executable: ${UV_BIN}" >&2
  echo "Set UV_BIN to the uv executable path." >&2
  exit 2
fi
if [[ ! -e "${HDF5_INPUT}" ]]; then
  echo "error: HDF5 input does not exist: ${HDF5_INPUT}" >&2
  exit 2
fi
if [[ -d "${BASE_CHECKPOINT}" ]]; then
  BASE_MODEL_FILE="${BASE_CHECKPOINT}/model.safetensors"
else
  BASE_MODEL_FILE="${BASE_CHECKPOINT}"
fi
if [[ ! -f "${BASE_MODEL_FILE}" ]]; then
  echo "error: PI0.5 base weight is missing: ${BASE_MODEL_FILE}" >&2
  echo "Upload the PyTorch model there, or set BASE_CHECKPOINT=/path/to/model-or-directory." >&2
  exit 2
fi
if [[ ! -f "${ADAPTER}" ]]; then
  echo "error: LoRA adapter is missing: ${ADAPTER}" >&2
  exit 2
fi
if [[ ! -f "${NORM_STATS}" ]]; then
  echo "error: normalization statistics are missing: ${NORM_STATS}" >&2
  exit 2
fi

mkdir -p "${OUTPUT_DIR}"
LOG_FILE="${OUTPUT_DIR}/inference.log"

echo "HDF5 input:     ${HDF5_INPUT}"
echo "Base checkpoint:${BASE_CHECKPOINT}"
echo "LoRA adapter:   ${ADAPTER}"
echo "Norm stats:     ${NORM_STATS}"
echo "Output:         ${OUTPUT_DIR}"
echo "Visible GPU:    ${GPU_ID} (model device cuda:0)"

CUDA_VISIBLE_DEVICES="${GPU_ID}" \
UV_CACHE_DIR="${UV_CACHE_DIR:-${WORKSPACE_ROOT}/.uv-cache}" \
UV_LINK_MODE="copy" \
PYTHONUNBUFFERED=1 \
"${UV_BIN}" run --project "${OPENPI_ROOT}" --frozen --offline \
  python -m openpi.sft_shiji.infer \
  --hdf5 "${HDF5_INPUT}" \
  --base-checkpoint "${BASE_CHECKPOINT}" \
  --adapter "${ADAPTER}" \
  --norm-stats "${NORM_STATS}" \
  --output-dir "${OUTPUT_DIR}" \
  --diffusion-steps "${DIFFUSION_STEPS}" \
  --fps "${FPS}" \
  "$@" \
  2>&1 | tee "${LOG_FILE}"

echo "Inference completed: ${OUTPUT_DIR}"
