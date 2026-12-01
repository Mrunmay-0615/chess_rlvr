#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# One-command Self-Play GRPO GPU trainer for Colab (T4 / L4 / A100).
# Reads SFT v2 base checkpoint from Google Drive (or local /content) and
# saves GRPO checkpoints directly to Google Drive if mounted.
# ==============================================================================

DRIVE_SFT_CKPT="${DRIVE_SFT_CKPT:-/content/drive/MyDrive/chess_rlvr/checkpoints/sft_v3/sft_base.pt}"
LOCAL_SFT_CKPT="${LOCAL_SFT_CKPT:-/content/checkpoints/sft_v3/sft_base.pt}"
INIT_CKPT="${INIT_CKPT:-}"
FENS_PATH="${FENS_PATH:-/content/chess_rlvr/data/rl_start_fens.jsonl}"
DRIVE_CKPT_DIR="${DRIVE_CKPT_DIR:-/content/drive/MyDrive/chess_rlvr/checkpoints/rl_grpo_v3}"
LOCAL_CKPT_DIR="${LOCAL_CKPT_DIR:-/content/checkpoints/rl_grpo_v3}"
CONFIG="${CONFIG:-configs/rl_selfplay_grpo.yaml}"

echo "=== 1. Checking GPU ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo "=== 2. Installing Dependencies ==="
pip install -q python-chess pyyaml

if [ -f "${DRIVE_SFT_CKPT}" ]; then
  SFT_CKPT="${DRIVE_SFT_CKPT}"
elif [ -f "${LOCAL_SFT_CKPT}" ]; then
  SFT_CKPT="${LOCAL_SFT_CKPT}"
else
  echo "[ERROR] SFT v2 checkpoint not found at ${DRIVE_SFT_CKPT} or ${LOCAL_SFT_CKPT}!"
  exit 1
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
  echo "  Init ckpt: ${INIT_CKPT} (weights-only, fresh optimizer)"
fi

echo "=== 3. Launching Self-Play GRPO Training ==="
echo "  SFT anchor: ${SFT_CKPT}"
echo "  FEN book  : ${FENS_PATH}"
echo "  Out dir   : ${CKPT_DIR}"

python -u scripts/train_selfplay_rl.py \
  --config "${CONFIG}" \
  --sft-ckpt "${SFT_CKPT}" \
  ${INIT_ARGS[@]+"${INIT_ARGS[@]}"} \
  --fens-path "${FENS_PATH}" \
  --checkpoint-dir "${CKPT_DIR}" \
  --resume
