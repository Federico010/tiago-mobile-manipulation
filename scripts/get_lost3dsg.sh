#!/usr/bin/env bash
# Fetches LOST-3DSG (Lab-RoCoCo-Sapienza) at the commit this project was built on and applies our
# changes to it (camera transform for TIAGo, encoder-decoder models, prompts, object manager).
# Run once from the repository root before building the Docker image.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/exchange/src/lost-3dsg"
REV=2175d82
if [ ! -d "$DEST/.git" ]; then
  git clone https://github.com/Lab-RoCoCo-Sapienza/lost-3dsg.git "$DEST"
fi
cd "$DEST"
git checkout -q "$REV"
if git apply --check "$ROOT/patches/lost-3dsg.patch" 2>/dev/null; then
  git apply "$ROOT/patches/lost-3dsg.patch"
  echo "LOST-3DSG ready in $DEST (upstream $REV + patches/lost-3dsg.patch)"
else
  echo "Patch already applied or tree modified; leaving $DEST as it is."
fi
