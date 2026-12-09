#!/usr/bin/env bash
# Legacy name kept for compatibility; one canonical bootstrap.
set -euo pipefail
exec bash "$(dirname "$0")/runpod_bootstrap.sh" "$@"
