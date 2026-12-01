#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# One-command Tactical-Curriculum Self-Play PPO + GAE trainer for Colab
# (defaults to SFT v4 38.4M base; override DRIVE_SFT_CKPT for SFT v3).
# ==============================================================================

DRIVE_SFT_CKPT="${DRIVE_SFT_CKPT:-/content/drive/MyDrive/chess_rlvr/checkpoints/sft_v4_38m/sft_base.pt}"
LOCAL_SFT_CKPT="${LOCAL_SFT_CKPT:-/content/checkpoints/sft_v4_38m/sft_base.pt}"
FENS_PATH="${FENS_PATH:-/content/chess_rlvr/data/rl_start_fens.jsonl}"
TACTICAL_FENS_PATH="${TACTICAL_FENS_PATH:-/content/chess_rlvr/data/rl_tactical_fens.jsonl}"
DRIVE_CKPT_DIR="${DRIVE_CKPT_DIR:-/content/drive/MyDrive/chess_rlvr/checkpoints/rl_ppo_v4_tactical}"
LOCAL_CKPT_DIR="${LOCAL_CKPT_DIR:-/content/checkpoints/rl_ppo_v4_tactical}"
CONFIG="${CONFIG:-configs/rl_selfplay_ppo_tactical.yaml}"

echo "=== 1. Checking GPU ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo "=== 2. Installing Dependencies ==="
pip install -q python-chess pyyaml

if [ -f "${DRIVE_SFT_CKPT}" ]; then
  SFT_CKPT="${DRIVE_SFT_CKPT}"
elif [ -f "${LOCAL_SFT_CKPT}" ]; then
  SFT_CKPT="${LOCAL_SFT_CKPT}"
else
  echo "[ERROR] SFT checkpoint not found at ${DRIVE_SFT_CKPT} or ${LOCAL_SFT_CKPT}!"
  exit 1
fi

if [ -d "/content/drive/MyDrive" ]; then
  CKPT_DIR="${DRIVE_CKPT_DIR}"
else
  CKPT_DIR="${LOCAL_CKPT_DIR}"
  echo "[WARN] Google Drive not mounted; saving checkpoints locally to ${CKPT_DIR}"
fi
mkdir -p "${CKPT_DIR}"

echo "=== 3. Launching Tactical-Curriculum Self-Play PPO + GAE ==="
echo "  SFT base     : ${SFT_CKPT}"
echo "  Game FENs    : ${FENS_PATH}"
echo "  Tactical FENs: ${TACTICAL_FENS_PATH}"
echo "  Out dir      : ${CKPT_DIR}"

python -u scripts/train_selfplay_rl.py \
  --algo ppo \
  --config "${CONFIG}" \
  --sft-ckpt "${SFT_CKPT}" \
  --fens-path "${FENS_PATH}" \
  --tactical-fens-path "${TACTICAL_FENS_PATH}" \
  --checkpoint-dir "${CKPT_DIR}" \
  --resume
