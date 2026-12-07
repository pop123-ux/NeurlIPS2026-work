#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Make standalone installer binaries visible in new RunPod shells.
export PATH="$HOME/.local/bin:$HOME/bin:$HOME/.codex/bin:$PATH"
command -v codex >/dev/null || { echo "Install first: bash scripts/install_codex.sh" >&2; exit 2; }
if [[ -v CODEX_THREAD_ID || -v CODEX_TOOL_CALL_ID ]]; then
 echo "Already inside Codex. Do NOT start a nested Codex process; enter the next instruction in the current UI." >&2
 exit 2
fi
echo "Codex context: AGENTS.md. Do NOT ask Codex to run codex_capture.sh or start more Codex agents."
if command -v unshare >/dev/null 2>&1 && ! unshare --user --map-root-user true >/dev/null 2>&1; then
 echo "WARNING: Pod's Linux user namespaces are disabled. Codex workspace-write commands may fail with bwrap namespace errors." >&2
 echo "Preferred: run an isolated environment that supports namespaces." >&2
 echo "If this is your own trusted, isolated GPU pod, with NO unrelated secrets/credentials," >&2
 echo "you may explicitly opt into unsandboxed Codex using:" >&2
 echo "  N2026_UNCONFINED_CODEX=1 bash scripts/codex_start.sh" >&2
 echo "This disables Codex's filesystem/network sandbox. Keep external safeguards in place." >&2
fi
if [[ -v N2026_UNCONFINED_CODEX && "$N2026_UNCONFINED_CODEX" == "1" ]]; then
 echo "EXPLICIT UNSANDBOXED MODE: Codex has full pod filesystem and network access." >&2
 echo "Do not grant on untrusted/shared pods or pods containing sensitive credentials." >&2
 exec codex --sandbox danger-full-access --ask-for-approval on-request
fi
exec codex --sandbox workspace-write --ask-for-approval on-request
