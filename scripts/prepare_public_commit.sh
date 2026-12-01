#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Reset `chess_rlvr` git history to a SINGLE clean commit: "Upload to GitHub".
#
# Run this before every public GitHub update so the public repository strictly
# ever contains ONE commit with zero prior history, secrets, or large binaries.
#
# Usage:
#   bash scripts/prepare_public_commit.sh          # Prepare local 1-commit `main`
#   bash scripts/prepare_public_commit.sh --push   # Also force-push to origin/main
# ==============================================================================

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DO_PUSH="${1:-}"

cd "${REPO_DIR}"

echo "=== 1. Auditing working tree for secrets & local paths ==="
if grep -rnE "lip_[A-Za-z0-9]{10,}|/Users/mrunmay|file:///Users" \
  --exclude-dir=.git --exclude-dir=checkpoints --exclude-dir=logs \
  --exclude-dir=data --exclude-dir=portfolio --exclude-dir=__pycache__ \
  --exclude="prepare_public_commit.sh" . ; then
  echo "[ERROR] Found potential secret token or hardcoded local path above! Aborting."
  exit 1
fi
echo "Audit passed (0 tokens, 0 hardcoded local paths)."

echo "=== 2. Building fresh orphan single-commit branch ==="
git checkout --orphan _public_single_commit
git rm -rf --cached . >/dev/null 2>&1 || true
git add -A

echo "=== 3. Checking staged files for accidental large binaries (>5 MB) ==="
LARGE_FILES=$(git diff --cached --name-only | while IFS= read -r f; do
  if [ -f "$f" ]; then
    sz=$(stat -f%z "$f" 2>/dev/null || stat -c%s "$f")
    if [ "${sz}" -gt 5242880 ]; then
      echo "$f (${sz} bytes)"
    fi
  fi
done)
if [ -n "${LARGE_FILES}" ]; then
  echo "[ERROR] Large file(s) staged (>5 MB):"
  echo "${LARGE_FILES}"
  git checkout -f main
  git branch -D _public_single_commit >/dev/null 2>&1 || true
  exit 1
fi

git commit -m "Upload to GitHub"
git branch -M main
git gc --prune=now --aggressive >/dev/null 2>&1 || true

COMMIT_COUNT=$(git rev-list --count HEAD)
FILE_COUNT=$(git ls-files | wc -l | tr -d ' ')
echo "=== 4. Verified clean single-commit repo ==="
echo "  Branch      : $(git branch --show-current)"
echo "  Commit count: ${COMMIT_COUNT}"
echo "  Tracked files: ${FILE_COUNT}"
git log --oneline -n 5

if [ "${DO_PUSH}" = "--push" ]; then
  echo "=== 5. Force-pushing single commit to origin/main ==="
  git push --force origin main
else
  echo ""
  echo "Ready to publish! Run when you want to update GitHub:"
  echo "  git -C ${REPO_DIR} push --force origin main"
fi
