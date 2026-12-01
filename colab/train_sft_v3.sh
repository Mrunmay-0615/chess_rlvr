#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# One-command SFT v3 (Stockfish Policy + Value Distillation) trainer for Colab.
# Warm-starts from SFT v2 weights, trains Policy + Value heads in native FP16/BF16,
# and saves checkpoints directly to Google Drive if mounted.
# ==============================================================================

DRIVE_DATA_DIR="${DRIVE_DATA_DIR:-/content/drive/MyDrive/chess_rlvr/data/sft_v3_eval}"
LOCAL_DATA_DIR="${LOCAL_DATA_DIR:-/content/data/sft_v3_eval}"
INIT_CKPT="${INIT_CKPT:-/content/drive/MyDrive/chess_rlvr/checkpoints/sft_v2/sft_base.pt}"
DRIVE_CKPT_DIR="${DRIVE_CKPT_DIR:-/content/drive/MyDrive/chess_rlvr/checkpoints/sft_v3}"
LOCAL_CKPT_DIR="${LOCAL_CKPT_DIR:-/content/checkpoints/sft_v3}"
CONFIG="${CONFIG:-configs/sft_v3_eval.yaml}"
EPOCHS="${EPOCHS:-2}"
EVAL_EVERY="${EVAL_EVERY:-1500}"

echo "=== 1. Checking GPU ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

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

INIT_ARGS=()
if [ -n "${INIT_CKPT}" ] && [ -f "${INIT_CKPT}" ]; then
  INIT_ARGS=(--init-ckpt "${INIT_CKPT}")
  echo "Warm-starting from ${INIT_CKPT}"
fi

echo "=== 4. Launching SFT v3 (Policy + Value) Training ==="
python -u scripts/train_sft.py \
  --config "${CONFIG}" \
  --data-dir "${LOCAL_DATA_DIR}" \
  --checkpoint-dir "${CKPT_DIR}" \
  ${INIT_ARGS[@]+"${INIT_ARGS[@]}"} \
  --epochs "${EPOCHS}" \
  --eval-every "${EVAL_EVERY}" \
  --num-workers 2 \
  --resume
