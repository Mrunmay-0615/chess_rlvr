#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Stage-2 Soft-Target MultiPV Stockfish Distillation on Colab T4.
# 1. Streams 1.5M high-depth (depth >= 24, MultiPV >= 2) Stockfish evals directly
#    from Lichess eval DB -> /content/data/sft_v4_multipv (~12 min on Colab).
# 2. Warm-starts from Drive `sft_v4_38m/sft_base.pt` and trains 4 epochs (~1 hr),
#    evaluating MultiPV KL + 1k puzzles + 128g H2H vs SFT v4 every epoch!
# ==============================================================================

DRIVE_SFT_CKPT="${DRIVE_SFT_CKPT:-/content/drive/MyDrive/chess_rlvr/checkpoints/sft_v4_38m/sft_base.pt}"
LOCAL_DATA_DIR="${LOCAL_DATA_DIR:-/content/data/sft_v4_multipv}"
DRIVE_CKPT_DIR="${DRIVE_CKPT_DIR:-/content/drive/MyDrive/chess_rlvr/checkpoints/sft_v4_stage2_multipv}"
LOCAL_CKPT_DIR="${LOCAL_CKPT_DIR:-/content/checkpoints/sft_v4_stage2_multipv}"
CONFIG="${CONFIG:-configs/sft_v4_stage2_multipv.yaml}"
MAX_POSITIONS="${MAX_POSITIONS:-1500000}"
MIN_DEPTH="${MIN_DEPTH:-24}"
TAU="${TAU:-0.05}"

echo "=== 1. Checking GPU & RAM ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
free -h | head -n 2

echo "=== 2. Installing Dependencies ==="
pip install -q python-chess zstandard pyyaml tqdm

if [ ! -f "${DRIVE_SFT_CKPT}" ]; then
  echo "[ERROR] Stage-1 SFT v4 checkpoint not found at ${DRIVE_SFT_CKPT}!"
  exit 1
fi

echo "=== 3. Building / Checking High-Depth MultiPV Dataset (depth>=${MIN_DEPTH}, N=${MAX_POSITIONS}) ==="
if [ ! -f "${LOCAL_DATA_DIR}/metadata.json" ]; then
  python -u data/multipv_sft.py \
    --output-dir "${LOCAL_DATA_DIR}" \
    --max-positions "${MAX_POSITIONS}" \
    --min-depth "${MIN_DEPTH}" \
    --min-pvs 2 \
    --tau "${TAU}"
else
  echo "Found cached MultiPV dataset at ${LOCAL_DATA_DIR}"
  cat "${LOCAL_DATA_DIR}/metadata.json"
fi

if [ -d "/content/drive/MyDrive" ]; then
  CKPT_DIR="${DRIVE_CKPT_DIR}"
else
  CKPT_DIR="${LOCAL_CKPT_DIR}"
  echo "[WARN] Google Drive not mounted; saving checkpoints locally to ${CKPT_DIR}"
fi
mkdir -p "${CKPT_DIR}"

echo "=== 4. Launching Stage-2 Soft-Target MultiPV SFT ==="
echo "  Init ckpt: ${DRIVE_SFT_CKPT}"
echo "  Data dir : ${LOCAL_DATA_DIR}"
echo "  Out dir  : ${CKPT_DIR}"

python -u scripts/train_sft_multipv.py \
  --config "${CONFIG}" \
  --init-ckpt "${DRIVE_SFT_CKPT}" \
  --data-dir "${LOCAL_DATA_DIR}" \
  --checkpoint-dir "${CKPT_DIR}" \
  --resume
