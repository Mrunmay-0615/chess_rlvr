#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Off-Policy Pretrained Dueling Double-DQN (Negamax TD + Replay Buffer) on Colab
# Starts directly from SFT v4 (38.4M) Policy + Value checkpoint.
# ==============================================================================

DRIVE_SFT_CKPT="${DRIVE_SFT_CKPT:-/content/drive/MyDrive/chess_rlvr/checkpoints/sft_v4_38m/sft_base.pt}"
LOCAL_SFT_CKPT="${LOCAL_SFT_CKPT:-/content/checkpoints/sft_v4_38m/sft_base.pt}"
FENS_PATH="${FENS_PATH:-/content/chess_rlvr/data/rl_start_fens.jsonl}"
TACTICAL_FENS_PATH="${TACTICAL_FENS_PATH:-/content/chess_rlvr/data/rl_tactical_fens.jsonl}"
DRIVE_CKPT_DIR="${DRIVE_CKPT_DIR:-/content/drive/MyDrive/chess_rlvr/checkpoints/rl_dqn_v4}"
LOCAL_CKPT_DIR="${LOCAL_CKPT_DIR:-/content/checkpoints/rl_dqn_v4}"
CONFIG="${CONFIG:-configs/rl_dqn_v4.yaml}"

echo "=== 1. Checking GPU ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo "=== 2. Installing Dependencies ==="
pip install -q python-chess pyyaml

if [ -f "${DRIVE_SFT_CKPT}" ]; then
  SFT_CKPT="${DRIVE_SFT_CKPT}"
elif [ -f "${LOCAL_SFT_CKPT}" ]; then
  SFT_CKPT="${LOCAL_SFT_CKPT}"
else
  echo "[ERROR] SFT v4 checkpoint not found at ${DRIVE_SFT_CKPT} or ${LOCAL_SFT_CKPT}!"
  exit 1
fi

if [ -d "/content/drive/MyDrive" ]; then
  CKPT_DIR="${DRIVE_CKPT_DIR}"
else
  CKPT_DIR="${LOCAL_CKPT_DIR}"
  echo "[WARN] Google Drive not mounted; saving checkpoints locally to ${CKPT_DIR}"
fi
mkdir -p "${CKPT_DIR}"

echo "=== 3. Launching Off-Policy Dueling Double-DQN (from SFT v4) ==="
echo "  SFT v4 base  : ${SFT_CKPT}"
echo "  Game FENs    : ${FENS_PATH}"
echo "  Tactical FENs: ${TACTICAL_FENS_PATH}"
echo "  Out dir      : ${CKPT_DIR}"

python -u scripts/train_dqn.py \
  --config "${CONFIG}" \
  --sft-ckpt "${SFT_CKPT}" \
  --fens-path "${FENS_PATH}" \
  --tactical-fens-path "${TACTICAL_FENS_PATH}" \
  --checkpoint-dir "${CKPT_DIR}" \
  --resume
