#!/usr/bin/env bash
# Capture a REAL Codex CLI JSON event trace for a reproducibility session.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v codex >/dev/null || { echo "Install Codex first" >&2; exit 2; }
if [[ $# -lt 1 ]]; then
 echo "Usage: bash scripts/codex_capture.sh 'Read AGENTS.md; audit and run paper 2505.23086...'" >&2
 exit 2
fi
mkdir -p runs/agents
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
file="runs/agents/codex_$stamp.jsonl"
echo "Logging genuine Codex events to $file"
# --json emits machine-readable tool events and session metadata, not a fictional trace.
codex exec --json --sandbox workspace-write "$1" | tee "$file"
echo "Before uploading an agent trace, inspect it for credentials, private paths and personal data."
