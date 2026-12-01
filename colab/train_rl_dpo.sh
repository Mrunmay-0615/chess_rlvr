#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Iterative DPO (Mixed 75% Stockfish Real-Game + 25% Tactical Blunder Pairs)
# Starts from SFT v4 (38.4M) and saves to Drive `checkpoints/rl_dpo_v4_mixed`.
# ==============================================================================

DRIVE_SFT_CKPT="${DRIVE_SFT_CKPT:-/content/drive/MyDrive/chess_rlvr/checkpoints/sft_v4_38m/sft_base.pt}"
LOCAL_DATA_DIR="${LOCAL_DATA_DIR:-/content/data/sft_v3_eval_250k}"
FULL_LOCAL_DATA_DIR="/content/data/sft_v3_eval"
PUZZLES_PATH="${PUZZLES_PATH:-/content/chess_rlvr/data/puzzles_100k.jsonl}"
FENS_PATH="${FENS_PATH:-/content/chess_rlvr/data/rl_start_fens.jsonl}"
DRIVE_CKPT_DIR="${DRIVE_CKPT_DIR:-/content/drive/MyDrive/chess_rlvr/checkpoints/rl_dpo_v4_mixed}"
LOCAL_CKPT_DIR="${LOCAL_CKPT_DIR:-/content/checkpoints/rl_dpo_v4_mixed}"
CONFIG="${CONFIG:-configs/rl_dpo_v4.yaml}"

echo "=== 1. Checking GPU ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo "=== 2. Installing Dependencies ==="
pip install -q python-chess pyyaml

if [ ! -f "${DRIVE_SFT_CKPT}" ]; then
  echo "[ERROR] SFT v4 checkpoint not found at ${DRIVE_SFT_CKPT}!"
  exit 1
fi

if [ -f "${LOCAL_DATA_DIR}/targets.npy" ]; then
  EVAL_DB_DIR="${LOCAL_DATA_DIR}"
elif [ -f "${FULL_LOCAL_DATA_DIR}/targets.npy" ]; then
  EVAL_DB_DIR="${FULL_LOCAL_DATA_DIR}"
else
  echo "[ERROR] Stockfish eval DB not found at ${LOCAL_DATA_DIR} or ${FULL_LOCAL_DATA_DIR}!"
  exit 1
fi

if [ -d "/content/drive/MyDrive" ]; then
  CKPT_DIR="${DRIVE_CKPT_DIR}"
else
  CKPT_DIR="${LOCAL_CKPT_DIR}"
  echo "[WARN] Google Drive not mounted; saving checkpoints locally to ${CKPT_DIR}"
fi
mkdir -p "${CKPT_DIR}"

echo "=== 3. Launching Mixed Iterative DPO (from SFT v4) ==="
echo "  SFT v4 base: ${DRIVE_SFT_CKPT}"
echo "  Eval DB    : ${EVAL_DB_DIR}"
echo "  Puzzles    : ${PUZZLES_PATH}"
echo "  Out dir    : ${CKPT_DIR}"

python -u scripts/train_dpo.py \
  --config "${CONFIG}" \
  --sft-ckpt "${DRIVE_SFT_CKPT}" \
  --puzzles-path "${PUZZLES_PATH}" \
  --eval-db-dir "${EVAL_DB_DIR}" \
  --fens-path "${FENS_PATH}" \
  --checkpoint-dir "${CKPT_DIR}" \
  --resume
