#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# One-command AlphaZero-Style Batched MCTS Self-Play RL Trainer for Colab.
# Loads SFT v3 (Policy + Value) from Google Drive and saves AlphaZero checkpoints
# directly to Google Drive if mounted.
# ==============================================================================

DRIVE_SFT_CKPT="${DRIVE_SFT_CKPT:-/content/drive/MyDrive/chess_rlvr/checkpoints/sft_v3/sft_base.pt}"
LOCAL_SFT_CKPT="${LOCAL_SFT_CKPT:-/content/checkpoints/sft_v3/sft_base.pt}"
FENS_PATH="${FENS_PATH:-/content/chess_rlvr/data/rl_start_fens.jsonl}"
DRIVE_CKPT_DIR="${DRIVE_CKPT_DIR:-/content/drive/MyDrive/chess_rlvr/checkpoints/rl_alphazero_v3}"
LOCAL_CKPT_DIR="${LOCAL_CKPT_DIR:-/content/checkpoints/rl_alphazero_v3}"
CONFIG="${CONFIG:-configs/rl_alphazero.yaml}"

echo "=== 1. Checking GPU ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo "=== 2. Installing Dependencies ==="
pip install -q python-chess pyyaml

if [ -f "${DRIVE_SFT_CKPT}" ]; then
  SFT_CKPT="${DRIVE_SFT_CKPT}"
elif [ -f "${LOCAL_SFT_CKPT}" ]; then
  SFT_CKPT="${LOCAL_SFT_CKPT}"
else
  echo "[ERROR] SFT v3 checkpoint not found at ${DRIVE_SFT_CKPT} or ${LOCAL_SFT_CKPT}!"
  exit 1
fi

if [ -d "/content/drive/MyDrive" ]; then
  CKPT_DIR="${DRIVE_CKPT_DIR}"
else
  CKPT_DIR="${LOCAL_CKPT_DIR}"
  echo "[WARN] Google Drive not mounted; saving checkpoints locally to ${CKPT_DIR}"
fi
mkdir -p "${CKPT_DIR}"

echo "=== 3. Launching AlphaZero MCTS Self-Play RL ==="
echo "  SFT v3 base: ${SFT_CKPT}"
echo "  FEN book   : ${FENS_PATH}"
echo "  Out dir    : ${CKPT_DIR}"

python -u scripts/train_alphazero.py \
  --config "${CONFIG}" \
  --sft-ckpt "${SFT_CKPT}" \
  --fens-path "${FENS_PATH}" \
  --checkpoint-dir "${CKPT_DIR}" \
  --resume
