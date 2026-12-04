#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
command -v codex >/dev/null || { echo "Install first: bash scripts/install_codex.sh" >&2; exit 2; }
echo "Codex context: AGENTS.md. Suggested prompt: audit docs/CAMPAIGN.md, run pytest, inspect blocked jobs, execute a real pilot and preserve evidence."
exec codex
