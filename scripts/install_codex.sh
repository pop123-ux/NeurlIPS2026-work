#!/usr/bin/env bash
set -euo pipefail
if ! command -v npm >/dev/null 2>&1; then
  echo "Node.js and npm required. Install a supported Node LTS then rerun." >&2
  exit 2
fi
if [[ -v CODEX_THREAD_ID || -v CODEX_TOOL_CALL_ID ]]; then
 echo "Already inside Codex. Run this installer only in the outside JupyterLab terminal." >&2
 exit 2
fi
npm install -g @openai/codex@latest
codex --version
echo "From an OUTER shell, start with bash scripts/codex_start.sh; never invoke another Codex from inside Codex."
