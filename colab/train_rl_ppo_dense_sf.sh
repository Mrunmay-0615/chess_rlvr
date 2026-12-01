#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Pathway 2: Stockfish-Critic Dense Per-Move Advantage PPO + GAE on Colab.
# Auto-installs Stockfish via apt-get, initializes weights from Stage-1
# `rl_ppo_v4_tactical/ppo_best.pt`, keeps `SFT v4` as anchor.
# ==============================================================================

DRIVE_SFT_CKPT="${DRIVE_SFT_CKPT:-/content/drive/MyDrive/chess_rlvr/checkpoints/sft_v4_38m/sft_base.pt}"
DRIVE_INIT_CKPT="${DRIVE_INIT_CKPT:-/content/drive/MyDrive/chess_rlvr/checkpoints/rl_ppo_v4_tactical/ppo_best.pt}"
FENS_PATH="${FENS_PATH:-/content/chess_rlvr/data/rl_start_fens.jsonl}"
TACTICAL_FENS_PATH="${TACTICAL_FENS_PATH:-/content/chess_rlvr/data/rl_tactical_fens.jsonl}"
DRIVE_CKPT_DIR="${DRIVE_CKPT_DIR:-/content/drive/MyDrive/chess_rlvr/checkpoints/rl_ppo_v4_dense_sf}"
LOCAL_CKPT_DIR="${LOCAL_CKPT_DIR:-/content/checkpoints/rl_ppo_v4_dense_sf}"
CONFIG="${CONFIG:-configs/rl_selfplay_ppo_dense_sf.yaml}"

echo "=== 1. Checking GPU & CPU ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
nproc

echo "=== 2. Installing Dependencies & Stockfish ==="
pip install -q python-chess pyyaml
if ! command -v stockfish >/dev/null 2>&1 && [ ! -x /usr/games/stockfish ]; then
  apt-get update -qq && apt-get install -y -qq stockfish
fi
echo "Stockfish: $(command -v stockfish || echo /usr/games/stockfish)"

if [ ! -f "${DRIVE_SFT_CKPT}" ]; then
  echo "[ERROR] SFT v4 anchor checkpoint not found at ${DRIVE_SFT_CKPT}!"
  exit 1
fi
if [ ! -f "${DRIVE_INIT_CKPT}" ]; then
  echo "[ERROR] Stage-1 PPO best checkpoint not found at ${DRIVE_INIT_CKPT}!"
  exit 1
fi

if [ -d "/content/drive/MyDrive" ]; then
  CKPT_DIR="${DRIVE_CKPT_DIR}"
else
  CKPT_DIR="${LOCAL_CKPT_DIR}"
  echo "[WARN] Google Drive not mounted; saving checkpoints locally to ${CKPT_DIR}"
fi
mkdir -p "${CKPT_DIR}"

echo "=== 3. Launching Pathway 2: Stockfish-Critic Dense PPO + GAE ==="
echo "  SFT v4 anchor: ${DRIVE_SFT_CKPT}"
echo "  Init weights : ${DRIVE_INIT_CKPT}"
echo "  Out dir      : ${CKPT_DIR}"

python -u scripts/train_selfplay_rl.py \
  --algo ppo \
  --config "${CONFIG}" \
  --sft-ckpt "${DRIVE_SFT_CKPT}" \
  --init-ckpt "${DRIVE_INIT_CKPT}" \
  --fens-path "${FENS_PATH}" \
  --tactical-fens-path "${TACTICAL_FENS_PATH}" \
  --checkpoint-dir "${CKPT_DIR}" \
  --resume
