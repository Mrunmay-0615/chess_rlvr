#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# One-command SFT v2 GPU trainer for Colab (Notebook or colab-ssh).
# Auto-detects GPU (A100 / L4 / T4), copies cached 5M dataset from Google Drive
# to fast local SSD, and trains with --resume support.
#
# Usage:
#   bash colab/train_sft_v2.sh
# ==============================================================================

DRIVE_DATA_DIR="${DRIVE_DATA_DIR:-/content/drive/MyDrive/chess_rlvr/data/sft_v2_5m}"
LOCAL_DATA_DIR="${LOCAL_DATA_DIR:-/content/data/sft_v2_5m}"
DRIVE_CKPT_DIR="${DRIVE_CKPT_DIR:-/content/drive/MyDrive/chess_rlvr/checkpoints/sft_v2}"
LOCAL_CKPT_DIR="${LOCAL_CKPT_DIR:-/content/checkpoints/sft_v2}"
EPOCHS="${EPOCHS:-6}"
EVAL_EVERY="${EVAL_EVERY:-800}"

echo "=== 1. Checking GPU ==="
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "[ERROR] No GPU detected (nvidia-smi not found)!"
  echo "        Enable a GPU runtime first (Colab: Runtime -> Change runtime type -> GPU,"
  echo "        or via CLI: colab ssh --help to pass the GPU flag)."
  exit 1
fi
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader | head -n 1)
echo "Detected GPU: ${GPU_NAME} (${GPU_MEM})"

# Auto-pick optimal config & batch size for the attached GPU
if echo "$GPU_NAME" | grep -qi "A100"; then
  CONFIG="configs/sft_v2_a100.yaml"
  BATCH_SIZE=2048
  LR="8e-4"
  WORKERS=8
elif echo "$GPU_NAME" | grep -qi "L4"; then
  CONFIG="configs/sft_v2_colab.yaml"
  BATCH_SIZE=1024
  LR="6e-4"
  WORKERS=4
else
  # T4 (15 GB, 2 CPU cores)
  CONFIG="configs/sft_v2_colab.yaml"
  BATCH_SIZE="${BATCH_SIZE:-1024}"
  LR="${LR:-6e-4}"
  WORKERS=2
fi
echo "Selected: config=${CONFIG} | batch_size=${BATCH_SIZE} | lr=${LR} | workers=${WORKERS} | epochs=${EPOCHS}"

echo "=== 2. Installing Dependencies ==="
pip install -q python-chess zstandard pyyaml tqdm

echo "=== 3. Checking Dataset ==="
if [ ! -f "${LOCAL_DATA_DIR}/metadata.json" ]; then
  if [ -f "${DRIVE_DATA_DIR}/metadata.json" ]; then
    echo "Copying dataset from Google Drive -> ${LOCAL_DATA_DIR}..."
    mkdir -p "$(dirname "${LOCAL_DATA_DIR}")"
    cp -r "${DRIVE_DATA_DIR}" "${LOCAL_DATA_DIR}"
  else
    echo "[ERROR] Dataset not found at ${LOCAL_DATA_DIR} or ${DRIVE_DATA_DIR}!"
    echo "        If using Google Drive, mount it first in a Colab cell:"
    echo "          from google.colab import drive; drive.mount('/content/drive')"
    echo "        and verify MyDrive/chess_rlvr/data/sft_v2_5m exists."
    exit 1
  fi
else
  echo "Found cached dataset at ${LOCAL_DATA_DIR}"
fi

# Save checkpoints directly to Google Drive if mounted, else local SSD
if [ -d "/content/drive/MyDrive" ]; then
  CKPT_DIR="${DRIVE_CKPT_DIR}"
else
  CKPT_DIR="${LOCAL_CKPT_DIR}"
  echo "[WARN] Google Drive not mounted; saving checkpoints locally to ${CKPT_DIR}"
fi
mkdir -p "${CKPT_DIR}"

echo "=== 4. Launching SFT v2 Training ==="
python -u scripts/train_sft.py \
  --config "${CONFIG}" \
  --data-dir "${LOCAL_DATA_DIR}" \
  --checkpoint-dir "${CKPT_DIR}" \
  --batch-size "${BATCH_SIZE}" \
  --lr "${LR}" \
  --epochs "${EPOCHS}" \
  --eval-every "${EVAL_EVERY}" \
  --num-workers "${WORKERS}" \
  --resume

echo "=== DONE! Checkpoints saved in ${CKPT_DIR} ==="
