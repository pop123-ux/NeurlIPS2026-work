#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pip install --upgrade pip
python -m pip install -e '.[research,dev]'
python -m pytest -q
python -m research.cli catalog
echo "Next: python -m research.cli claims"
echo "NOTE: Best Reproduction requires Modal, even if development uses RunPod."
