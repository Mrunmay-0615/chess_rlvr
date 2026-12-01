#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# SFT v4 (38.38M Spatial Chess Transformer, Policy + Value, 10 Epochs) for Colab.
# Uses FastInRAMBatchLoader + bs=512 x grad_accum=2 (1024 effective) in native FP16,
# saving checkpoints directly to Google Drive with automatic --resume across sessions.
# ==============================================================================

DRIVE_DATA_DIR="${DRIVE_DATA_DIR:-/content/drive/MyDrive/chess_rlvr/data/sft_v3_eval}"
LOCAL_DATA_DIR="${LOCAL_DATA_DIR:-/content/data/sft_v3_eval}"
DRIVE_CKPT_DIR="${DRIVE_CKPT_DIR:-/content/drive/MyDrive/chess_rlvr/checkpoints/sft_v4_38m}"
LOCAL_CKPT_DIR="${LOCAL_CKPT_DIR:-/content/checkpoints/sft_v4_38m}"
CONFIG="${CONFIG:-configs/sft_v4_38m.yaml}"
EPOCHS="${EPOCHS:-10}"
EVAL_EVERY="${EVAL_EVERY:-1500}"

echo "=== 1. Checking GPU & RAM ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
free -h | head -n 2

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
    exit 1
  fi
else
  echo "Found cached dataset at ${LOCAL_DATA_DIR}"
fi

if [ -d "/content/drive/MyDrive" ]; then
  CKPT_DIR="${DRIVE_CKPT_DIR}"
else
  CKPT_DIR="${LOCAL_CKPT_DIR}"
  echo "[WARN] Google Drive not mounted; saving checkpoints locally to ${CKPT_DIR}"
fi
mkdir -p "${CKPT_DIR}"

echo "=== 4. Launching SFT v4 (38.38M, 10 Epochs) Training ==="
python -u scripts/train_sft.py \
  --config "${CONFIG}" \
  --data-dir "${LOCAL_DATA_DIR}" \
  --checkpoint-dir "${CKPT_DIR}" \
  --epochs "${EPOCHS}" \
  --eval-every "${EVAL_EVERY}" \
  --resume
