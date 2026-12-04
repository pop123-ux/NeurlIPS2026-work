#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 ]]; then echo "Usage: bash scripts/install_paper_env.sh core|est|remasking|nbdiff|disentangle" >&2; exit 2; fi
cd "$(dirname "$0")/.."
paper="$1"
root="/workspace/.venvs"
py="python3.11"
case "$paper" in core|est|remasking|nbdiff|disentangle) ;; *) echo "Unsupported track" >&2; exit 2;; esac
command -v "$py" >/dev/null || { echo "Python 3.11 required" >&2; exit 2; }
mkdir -p "$root" vendor
venv="$root/neurlips_$paper"
[[ -e "$venv/bin/python" ]] || "$py" -m venv "$venv"
"$venv/bin/python" -m pip install --upgrade pip
case "$paper" in
 core)
  "$venv/bin/python" -m pip install -e '.[research,dev]'
 ;;
 est)
  [[ -f inputs/est_expressiveness.zip ]] || { echo "Missing privately supplied inputs/est_expressiveness.zip" >&2; exit 3; }
  "$venv/bin/python" -m pip install "torch==2.4.0" --index-url https://download.pytorch.org/whl/cu124
  "$venv/bin/python" -m pip install "e3nn==0.5.7" "torch-geometric==2.6.1" "numpy==1.26.4" "scipy==1.16.1" "sympy==1.13.1" "opt-einsum==3.4.0" "opt-einsum-fx==0.1.4" "scikit-learn==1.7.1" "tqdm==4.66.4"
  "$venv/bin/python" -m pip install -e . --no-deps
  "$venv/bin/python" -c 'import torch,e3nn,torch_geometric; print("EST",torch.__version__,torch.cuda.is_available())'
 ;;
 remasking)
  src="vendor/remasking-dllm"
  [[ -f "$src/requirements.txt" ]] || git clone --depth 1 https://github.com/stipefrkovic/remasking-dllm.git "$src"
  "$venv/bin/python" -m pip install -r "$src/requirements.txt"
  "$venv/bin/python" -m pip install -e . --no-deps
 ;;
 disentangle)
  "$venv/bin/python" -m pip install "torch>=2.3" "scikit-learn>=1.4" "numpy>=1.26" "pandas>=2.2" "scipy>=1.11"
  "$venv/bin/python" -m pip install -e . --no-deps
 ;;
 nbdiff)
  src="vendor/NBDiff"
  [[ -f "$src/requirements.txt" ]] || git clone --depth 1 https://github.com/YuchuanTian/NBDiff.git "$src"
  "$venv/bin/python" -m pip install -r "$src/requirements.txt"
  "$venv/bin/python" -m pip install -e . --no-deps
 ;;
esac
"$venv/bin/python" -m pip freeze > "$venv/n2026_pip_freeze.txt"
echo "Installed $paper environment: $venv"
