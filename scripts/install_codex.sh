#!/usr/bin/env bash
# Install official standalone Codex CLI; Node.js/npm are NOT required.
set -euo pipefail

if [[ -v CODEX_THREAD_ID || -v CODEX_TOOL_CALL_ID ]]; then
  echo "Already inside Codex. Run this only in the OUTER JupyterLab terminal." >&2
  exit 2
fi

export PATH="$HOME/.local/bin:$HOME/bin:$HOME/.codex/bin:$PATH"

if command -v codex >/dev/null 2>&1; then
  echo "Codex is already installed:"
  codex --version
  exit 0
fi

if ! command -v curl >/dev/null 2>&1; then
  echo "curl is required for the official standalone installer." >&2
  echo "On Debian/Ubuntu: apt-get update && apt-get install -y curl ca-certificates" >&2
  exit 2
fi

echo "Installing standalone Codex CLI via OpenAI official installer (no npm needed)..."
curl -fsSL https://chatgpt.com/codex/install.sh -o /tmp/openai-codex-install.sh
sh /tmp/openai-codex-install.sh

# The standalone installer usually installs under a user-owned binary directory.
export PATH="$HOME/.local/bin:$HOME/bin:$HOME/.codex/bin:$PATH"
hash -r
if ! command -v codex >/dev/null 2>&1; then
  echo "Codex may have installed but is not on PATH. Read the installer output and add its binary directory to PATH." >&2
  echo "Check: ls -l $HOME/.local/bin/codex $HOME/bin/codex $HOME/.codex/bin/codex 2>/dev/null" >&2
  exit 2
fi

codex --version
echo "Codex installed. Use bash scripts/codex_start.sh from an OUTER terminal."
echo "Do not launch a new Codex process from inside an existing Codex session."
