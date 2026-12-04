#!/usr/bin/env bash
# Compatibility wrapper: export an EXISTING Codex CLI session; do not spawn Codex.
# Safe to invoke from within Codex because this script never starts another agent.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 0 && "$1" != --* ]]; then
 echo "IMPORTANT: Passing a PROMPT to codex_capture.sh is obsolete and unsafe." >&2
 echo "This script no longer launches codex exec (which failed recursively on RunPod)." >&2
 echo "Instead, enter your prompt DIRECTLY in the open Codex UI." >&2
 echo "To export an existing local session, use: bash scripts/codex_capture.sh --list" >&2
 echo "Or: bash scripts/codex_capture.sh  (exports the latest matching session)" >&2
 exit 2
fi
exec python scripts/codex_export_session.py "$@"
