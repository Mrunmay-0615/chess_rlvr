#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Pure-CLI SFT v2 Launcher using Google's `colab` CLI (no browser notebook!).
#
# Usage:
#   bash chess_rlvr/colab/launch_remote_sft.sh [SESSION_ID]
# ==============================================================================

COLAB_BIN="${COLAB_BIN:-$(command -v colab || echo "$HOME/.local/bin/colab")}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_LOCAL="${PROJECT_DIR}/data/sft_v2_5m"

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

  # Jupyter /api/contents rejects large single uploads (>~50MB), so chunk files >35MB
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

echo "=== 1. Verifying remote GPU ==="
run_colab_exec <<'PYEOF'
import subprocess
print(subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]).decode().strip())
PYEOF

echo "=== 2. Packing & uploading local chess_rlvr code ==="
CODE_TAR="/tmp/chess_rlvr_code.tar.gz"
tar -czf "${CODE_TAR}" \
  --exclude='checkpoints' \
  --exclude='data/sft_1m' \
  --exclude='data/sft_v2_5m' \
  --exclude='data/puzzles_100k.jsonl' \
  --exclude='.git' \
  --exclude='__pycache__' \
  -C "${PROJECT_DIR}" .

"${COLAB_BIN}" upload ${SESSION_ARGS[@]+"${SESSION_ARGS[@]}"} "${CODE_TAR}" "/content/chess_rlvr_code.tar.gz"
run_colab_exec <<'PYEOF'
import os, subprocess
os.makedirs("/content/chess_rlvr", exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/chess_rlvr_code.tar.gz", "-C", "/content/chess_rlvr"], check=True)
print("Code extracted to /content/chess_rlvr")
PYEOF
rm -f "${CODE_TAR}"

echo "=== 3. Syncing 5M SFT v2 dataset ==="
# Check if dataset is already on local VM or already-mounted Drive (avoid blocking on interactive drivemount)
HAS_DATA=$(run_colab_exec <<'PYEOF' | tail -n 1 | tr -d '\r'
import os, shutil
local_dir = "/content/data/sft_v2_5m"
drive_dir = "/content/drive/MyDrive/chess_rlvr/data/sft_v2_5m"
if os.path.exists(f"{local_dir}/metadata.json") and os.path.exists(f"{local_dir}/legal_packed.npy"):
    print("YES")
elif os.path.exists(f"{drive_dir}/metadata.json"):
    os.makedirs(local_dir, exist_ok=True)
    for f in os.listdir(drive_dir):
        src = os.path.join(drive_dir, f)
        dst = os.path.join(local_dir, f)
        if os.path.isfile(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)
    print("YES")
else:
    print("NO")
PYEOF
)

if [ "${HAS_DATA}" != "YES" ]; then
  echo "Dataset not on Drive yet — uploading local data/sft_v2_5m in 35MB chunks..."
  run_colab_exec <<'PYEOF'
import os
os.makedirs("/content/data/sft_v2_5m", exist_ok=True)
PYEOF
  for f in metadata.json targets.npy meta.npy squares.npy legal_packed.npy; do
    echo "  Syncing ${f}..."
    upload_large_file "${DATA_LOCAL}/${f}" "/content/data/sft_v2_5m/${f}"
  done
else
  echo "Dataset ready at /content/data/sft_v2_5m!"
fi

echo "=== 4. Launching SFT v2 directly in Colab kernel (prevents 90-min idle disconnect) ==="
run_colab_exec <<'PYEOF'
import subprocess, sys
proc = subprocess.Popen(
    ["bash", "colab/train_sft_v2.sh"],
    cwd="/content/chess_rlvr",
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
with open("/content/sft_v2.log", "w") as logf:
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        logf.write(line)
        logf.flush()
rc = proc.wait()
if rc != 0:
    raise SystemExit(rc)
PYEOF

SFLAG="${SESSION_ARGS[*]:-}"
echo ""
echo "=================================================================="
echo " SFT v2 training complete!"
echo "=================================================================="
echo " Download ckpt: mkdir -p ${PROJECT_DIR}/checkpoints/sft_v2 && colab download ${SFLAG} /content/checkpoints/sft_v2/sft_base.pt ${PROJECT_DIR}/checkpoints/sft_v2/sft_base.pt"
