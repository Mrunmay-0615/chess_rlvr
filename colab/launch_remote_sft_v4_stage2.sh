#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Pure-CLI Stage-2 Soft-Target MultiPV Stockfish SFT Launcher for Colab.
#
# Usage:
#   caffeinate -ims bash chess_rlvr/colab/launch_remote_sft_v4_stage2.sh [SESSION_ID]
# ==============================================================================

COLAB_BIN="${COLAB_BIN:-$(command -v colab || echo "$HOME/.local/bin/colab")}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

SESSION_ARGS=()
if [ $# -ge 1 ]; then
  SESSION_ARGS=(-s "$1")
  echo "=== Target Colab Session: $1 ==="
else
  echo "=== Using active Colab session ==="
  "${COLAB_BIN}" sessions
fi

run_colab_exec() {
  "${COLAB_BIN}" exec ${SESSION_ARGS[@]+"${SESSION_ARGS[@]}"} --timeout 0
}

echo "=== 1. Verifying remote GPU ==="
run_colab_exec <<'PYEOF'
import subprocess
print(subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]).decode().strip())
PYEOF

echo "=== 2. Packing & uploading chess_rlvr code + eval files ==="
CODE_TAR="/tmp/chess_rlvr_sft_v4_stage2_code.tar.gz"
tar -czf "${CODE_TAR}" \
  --exclude='checkpoints' \
  --exclude='data/sft_1m' \
  --exclude='data/sft_v2_5m' \
  --exclude='data/sft_v3_eval' \
  --exclude='data/sft_v3_eval_250k' \
  --exclude='data/puzzles_100k.jsonl' \
  --exclude='data/rl_tactical_fens.jsonl' \
  --exclude='logs' \
  --exclude='portfolio' \
  --exclude='.git' \
  --exclude='__pycache__' \
  -C "${PROJECT_DIR}" .

ls -lh "${CODE_TAR}"
"${COLAB_BIN}" upload ${SESSION_ARGS[@]+"${SESSION_ARGS[@]}"} "${CODE_TAR}" "/content/chess_rlvr_sft_v4_stage2_code.tar.gz"
run_colab_exec <<'PYEOF'
import os, subprocess
os.makedirs("/content/chess_rlvr", exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/chess_rlvr_sft_v4_stage2_code.tar.gz", "-C", "/content/chess_rlvr"], check=True)
print("Code extracted to /content/chess_rlvr")
PYEOF
rm -f "${CODE_TAR}"

echo "=== 3. Launching Stage-2 Soft-Target MultiPV SFT in Colab kernel ==="
run_colab_exec <<'PYEOF'
import subprocess, sys
proc = subprocess.Popen(
    ["bash", "colab/train_sft_v4_stage2_multipv.sh"],
    cwd="/content/chess_rlvr",
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
with open("/content/sft_v4_stage2_multipv.log", "w") as logf:
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        logf.write(line)
        logf.flush()
rc = proc.wait()
if rc != 0:
    raise SystemExit(rc)
PYEOF
