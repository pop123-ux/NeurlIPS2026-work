#!/usr/bin/env bash
set -euo pipefail
if ! command -v npm >/dev/null 2>&1; then
  echo "Node.js and npm required. Install a supported Node LTS then rerun." >&2
  exit 2
fi
npm install -g @openai/codex@latest
codex --version
echo "Use bash scripts/codex_start.sh to launch the interactive CLI."
