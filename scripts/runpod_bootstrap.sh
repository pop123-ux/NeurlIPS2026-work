#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=/workspace/.cache/huggingface
export HF_HUB_CACHE=/workspace/.cache/huggingface/hub
mkdir -p "$HF_HOME" "$HF_HUB_CACHE" inputs outputs runs vendor plans
python -m pip install -e '.[research,dev]'
python -m pytest -q
python -m research.cli catalog
echo "Bootstrap complete. Run: python scripts/campaign.py preflight"
echo "Install model-specific environments with bash scripts/install_paper_env.sh <core|est|remasking|nbdiff>."
