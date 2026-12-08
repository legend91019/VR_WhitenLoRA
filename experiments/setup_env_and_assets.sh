#!/usr/bin/env bash
# ============================================================================
# One-Shot Environment & Asset Provisioning for VR-WhitenLoRA
# Usage:
#   bash experiments/setup_env_and_assets.sh [OPTIONAL_STORAGE_ROOT]
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_ROOT="${1:-${SCRIPT_DIR}/_storage}"

echo "=== [1/4] Preparing Workspace Directories & Symlinks at ${EXP_ROOT} ==="
mkdir -p "${EXP_ROOT}/models" "${EXP_ROOT}/data" "${SCRIPT_DIR}/results" "${EXP_ROOT}/_tmp" "${EXP_ROOT}/_hf_cache" "${EXP_ROOT}/_torch_cache"
if [ ! -e "${SCRIPT_DIR}/data" ] || [ -L "${SCRIPT_DIR}/data" ]; then
  ln -sfn "${EXP_ROOT}/data" "${SCRIPT_DIR}/data"
fi
if [ ! -e "${SCRIPT_DIR}/models" ] || [ -L "${SCRIPT_DIR}/models" ]; then
  ln -sfn "${EXP_ROOT}/models" "${SCRIPT_DIR}/models"
fi

export TMPDIR="${EXP_ROOT}/_tmp"
export TEMP="${EXP_ROOT}/_tmp"
export TMP="${EXP_ROOT}/_tmp"
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
export HF_HOME="${EXP_ROOT}/_hf_cache"
export HF_DATASETS_CACHE="${EXP_ROOT}/_hf_cache/datasets"
export MODELSCOPE_CACHE="${EXP_ROOT}/models/_ms_cache"
export TORCH_HOME="${EXP_ROOT}/_torch_cache"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTORCH_ALLOC_CONF="expandable_segments:True"

echo "=== [2/4] Verifying CUDA PyTorch & Installing Python Dependencies ==="
if python3 -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('Using PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda)"; then
  echo "  [OK] Keeping pre-installed CUDA-enabled PyTorch."
else
  python3 -m pip install --no-cache-dir "torch>=2.2.0"
fi

python3 -m pip install --no-cache-dir --upgrade \
  "transformers>=4.43.0" \
  "accelerate>=0.31.0" \
  "datasets>=2.19.0" \
  "huggingface_hub>=0.23.0" \
  "modelscope>=1.15.0" \
  "gdown>=5.1.0" \
  "sentencepiece" \
  "protobuf" \
  "scipy" \
  "matplotlib>=3.8.0" \
  "pytest>=8.0.0"

python3 -m pip uninstall -y brotli brotlicffi >/dev/null 2>&1 || true
rm -rf "${EXP_ROOT}/_tmp"/* 2>/dev/null || true

echo "=== [3/4] Staging Models & Verified 15-Task CL + 8-Task TRACE + MMLU/GSM8K Datasets ==="
python3 "${SCRIPT_DIR}/download_assets.py" \
  --data-root "${SCRIPT_DIR}/data" \
  --models-root "${SCRIPT_DIR}/models"

echo "=== [4/4] Running Unit Claims Suite & Worst-Case GPU Memory/Timing Probe ==="
python3 -m pytest "${SCRIPT_DIR}/tests" -q
python3 "${SCRIPT_DIR}/preflight_probe_gpu.py" \
  --models-root "${SCRIPT_DIR}/models" \
  --out "${SCRIPT_DIR}/results/preflight_probe_gpu.json"

echo "=== ALL ENVIRONMENT, DATASET & PRE-FLIGHT CHECKS PASSED! ==="
