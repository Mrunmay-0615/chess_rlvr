#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Pure-CLI SFT v4 (38.38M, 10 Epochs) Launcher using Google's `colab` CLI.
#
# Usage:
#   colab new --gpu T4 --high-mem
#   colab drivemount -s <SESSION_ID>
#   caffeinate -ims bash chess_rlvr/colab/launch_remote_sft_v4.sh <SESSION_ID>
# ==============================================================================

COLAB_BIN="${COLAB_BIN:-$(command -v colab || echo "$HOME/.local/bin/colab")}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_LOCAL="${PROJECT_DIR}/data/sft_v3_eval"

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

upload_large_file() {
  local local_file="$1"
  local remote_file="$2"
  local size_bytes
  size_bytes=$(stat -f%z "${local_file}")

  if [ "${size_bytes}" -le 36700160 ]; then
    "${COLAB_BIN}" upload ${SESSION_ARGS[@]+"${SESSION_ARGS[@]}"} "${local_file}" "${remote_file}"
    return
  fi

  local tmp_dir
  tmp_dir=$(mktemp -d)
  split -b 35m "${local_file}" "${tmp_dir}/part_"
  local parts=( "${tmp_dir}"/part_* )
  echo "    Splitting $(basename "${local_file}") into ${#parts[@]} chunks (35MB each)..."

  run_colab_exec <<PYEOF
import os, glob
os.makedirs("/tmp/upload_parts", exist_ok=True)
for p in glob.glob("/tmp/upload_parts/part_*"):
    os.remove(p)
PYEOF

  local idx=0
  for part in "${parts[@]}"; do
    idx=$((idx + 1))
    local bname
    bname=$(basename "${part}")
    echo "    [${idx}/${#parts[@]}] Uploading ${bname}..."
    "${COLAB_BIN}" upload ${SESSION_ARGS[@]+"${SESSION_ARGS[@]}"} "${part}" "/tmp/upload_parts/${bname}"
  done

  run_colab_exec <<PYEOF
import glob, os
parts = sorted(glob.glob("/tmp/upload_parts/part_*"))
os.makedirs(os.path.dirname("${remote_file}"), exist_ok=True)
with open("${remote_file}", "wb") as out:
    for p in parts:
        with open(p, "rb") as inp:
            while True:
                buf = inp.read(4 * 1024 * 1024)
                if not buf:
                    break
                out.write(buf)
        os.remove(p)
print("Reassembled ${remote_file} (" + str(os.path.getsize("${remote_file}")) + " bytes)")
PYEOF
  rm -rf "${tmp_dir}"
}

echo "=== 1. Verifying remote GPU & RAM ==="
run_colab_exec <<'PYEOF'
import subprocess
print(subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]).decode().strip())
print(subprocess.check_output(["free", "-h"]).decode().splitlines()[1])
PYEOF

echo "=== 2. Packing & uploading local chess_rlvr code ==="
CODE_TAR="/tmp/chess_rlvr_sft_v4_code.tar.gz"
tar -czf "${CODE_TAR}" \
  --exclude='checkpoints' \
  --exclude='data/sft_1m' \
  --exclude='data/sft_v2_5m' \
  --exclude='data/sft_v3_eval' \
  --exclude='data/puzzles_100k.jsonl' \
  --exclude='logs' \
  --exclude='portfolio' \
  --exclude='.git' \
  --exclude='__pycache__' \
  -C "${PROJECT_DIR}" .

"${COLAB_BIN}" upload ${SESSION_ARGS[@]+"${SESSION_ARGS[@]}"} "${CODE_TAR}" "/content/chess_rlvr_sft_v4_code.tar.gz"
run_colab_exec <<'PYEOF'
import os, subprocess
os.makedirs("/content/chess_rlvr", exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/chess_rlvr_sft_v4_code.tar.gz", "-C", "/content/chess_rlvr"], check=True)
print("Code extracted to /content/chess_rlvr")
PYEOF
rm -f "${CODE_TAR}"

echo "=== 3. Syncing 10M Stockfish Policy+Value dataset ==="
NEED_FILES=$(run_colab_exec <<'PYEOF' | tail -n 1 | tr -d '\r'
import os, shutil
local_dir = "/content/data/sft_v3_eval"
drive_dir = "/content/drive/MyDrive/chess_rlvr/data/sft_v3_eval"
required = ["metadata.json", "targets.npy", "values.npy", "meta.npy", "squares.npy", "legal_packed.npy"]
os.makedirs(local_dir, exist_ok=True)
if all(os.path.exists(f"{drive_dir}/{f}") for f in required):
    for f in required:
        src, dst = f"{drive_dir}/{f}", f"{local_dir}/{f}"
        if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(src):
            shutil.copy2(src, dst)
missing = [f for f in required if not os.path.exists(f"{local_dir}/{f}")]
print("NONE" if not missing else " ".join(missing))
PYEOF
)

if [ "${NEED_FILES}" != "NONE" ]; then
  echo "Uploading missing files to /content/data/sft_v3_eval: ${NEED_FILES}"
  for f in ${NEED_FILES}; do
    echo "  Syncing ${f}..."
    upload_large_file "${DATA_LOCAL}/${f}" "/content/data/sft_v3_eval/${f}"
  done
else
  echo "All 6 dataset files ready at /content/data/sft_v3_eval!"
fi

echo "=== 4. Launching SFT v4 (38.38M, 10 Epochs) directly in Colab kernel ==="
run_colab_exec <<'PYEOF'
import subprocess, sys
proc = subprocess.Popen(
    ["bash", "colab/train_sft_v4.sh"],
    cwd="/content/chess_rlvr",
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
with open("/content/sft_v4.log", "w") as logf:
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        logf.write(line)
        logf.flush()
rc = proc.wait()
if rc != 0:
    raise SystemExit(rc)
PYEOF
