#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Pure-CLI Mixed Iterative DPO Launcher for Colab.
# Uploads code + puzzles_100k.jsonl + compact 250k Stockfish train subset (~25 MB gz).
#
# Usage:
#   caffeinate -ims bash chess_rlvr/colab/launch_remote_dpo.sh [SESSION_ID]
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

echo "=== 2. Packing & uploading chess_rlvr code + puzzles_100k.jsonl ==="
CODE_TAR="/tmp/chess_rlvr_dpo_code.tar.gz"
tar -czf "${CODE_TAR}" \
  --exclude='checkpoints' \
  --exclude='data/sft_1m' \
  --exclude='data/sft_v2_5m' \
  --exclude='data/sft_v3_eval' \
  --exclude='data/sft_v3_eval_250k' \
  --exclude='data/rl_tactical_fens.jsonl' \
  --exclude='logs' \
  --exclude='portfolio' \
  --exclude='.git' \
  --exclude='__pycache__' \
  -C "${PROJECT_DIR}" .

ls -lh "${CODE_TAR}"
"${COLAB_BIN}" upload ${SESSION_ARGS[@]+"${SESSION_ARGS[@]}"} "${CODE_TAR}" "/content/chess_rlvr_dpo_code.tar.gz"
run_colab_exec <<'PYEOF'
import os, subprocess
os.makedirs("/content/chess_rlvr", exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/chess_rlvr_dpo_code.tar.gz", "-C", "/content/chess_rlvr"], check=True)
print("Code + puzzles_100k.jsonl extracted to /content/chess_rlvr")
PYEOF
rm -f "${CODE_TAR}"

echo "=== 3. Syncing 250k Stockfish depth>=18 train subset ==="
NEED_SF=$(run_colab_exec <<'PYEOF' | tail -n 1 | tr -d '\r'
import os
print("NO" if os.path.exists("/content/data/sft_v3_eval_250k/targets.npy") else "YES")
PYEOF
)
if [ "${NEED_SF}" = "YES" ]; then
  SF_TAR="/tmp/sft_v3_eval_250k.tar.gz"
  tar -czf "${SF_TAR}" -C "${PROJECT_DIR}/data" sft_v3_eval_250k
  ls -lh "${SF_TAR}"
  "${COLAB_BIN}" upload ${SESSION_ARGS[@]+"${SESSION_ARGS[@]}"} "${SF_TAR}" "/content/sft_v3_eval_250k.tar.gz"
  run_colab_exec <<'PYEOF'
import os, subprocess
os.makedirs("/content/data", exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/sft_v3_eval_250k.tar.gz", "-C", "/content/data"], check=True)
os.remove("/content/sft_v3_eval_250k.tar.gz")
print("250k Stockfish subset extracted to /content/data/sft_v3_eval_250k")
PYEOF
  rm -f "${SF_TAR}"
else
  echo "250k Stockfish subset already cached at /content/data/sft_v3_eval_250k!"
fi

echo "=== 4. Launching Mixed Iterative DPO (from SFT v4) ==="
run_colab_exec <<'PYEOF'
import subprocess, sys
proc = subprocess.Popen(
    ["bash", "colab/train_rl_dpo.sh"],
    cwd="/content/chess_rlvr",
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
with open("/content/rl_dpo_v4_mixed.log", "w") as logf:
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        logf.write(line)
        logf.flush()
rc = proc.wait()
if rc != 0:
    raise SystemExit(rc)
PYEOF
