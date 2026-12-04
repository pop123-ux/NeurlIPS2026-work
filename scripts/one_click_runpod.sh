#!/usr/bin/env bash
# Single launch command: setup, real benchmark inputs, only available genuine
# experiments, evidence compilation and private artifact staging.
# Never uploads or declares a paper falsified.
set -euo pipefail
cd "$(dirname "$0")/.."
profile="pilot"
if [[ $# -ge 1 ]]; then profile="$1"; fi
if [[ "$profile" != "pilot" && "$profile" != "full" ]]; then
 echo "Usage: bash scripts/one_click_runpod.sh pilot|full" >&2
 exit 2
fi
echo "NeurIPS 2026 campaign profile: $profile"
bash scripts/runpod_bootstrap.sh

if [[ ! -f inputs/nbdiff_prompts.jsonl ]]; then
 echo "Fetching fixed REAL GSM8K prompts for NBDiff..."
 python scripts/fetch_public_prompts.py --limit 32 || echo "Prompt download blocked; NBDiff will be skipped."
fi
if [[ ! -f inputs/dsprites.npz ]]; then
 echo "Fetching official DeepMind dSprites data..."
 python scripts/fetch_dsprites.py || echo "dSprites download blocked; VAE run will be skipped."
fi

# Expensive model stacks are only installed when their actual source/inputs exist.
if [[ -f inputs/est_expressiveness.zip && "$profile" == "full" ]]; then
 bash scripts/install_paper_env.sh est || echo "EST dependency installation blocked; retained logs/error."
fi
if [[ -d vendor/remasking-dllm || "$profile" == "pilot" || "$profile" == "full" ]]; then
 bash scripts/install_paper_env.sh remasking || echo "Remasking dependencies blocked; campaign will mark unavailable."
fi
if [[ -f inputs/nbdiff_prompts.jsonl && "${N2026_TRUST_REMOTE_CODE:-0}" == "1" ]]; then
 bash scripts/install_paper_env.sh nbdiff || echo "NBDiff dependencies blocked; campaign will mark unavailable."
fi
if [[ -f inputs/dsprites.npz ]]; then
 bash scripts/install_paper_env.sh disentangle || echo "dSprites VAE dependency installation blocked; campaign will mark unavailable."
fi

python scripts/campaign.py preflight
python scripts/campaign.py run --profile "$profile" --execute
python scripts/campaign.py report
for gen in runs/campaign_nbdiff_*/generations.jsonl; do
 if [[ -f "$gen" ]]; then
   python scripts/evaluate_nbdiff.py --generations "$gen" || echo "NBDiff numeric-score audit incomplete."
 fi
done
python scripts/compile_evidence.py || echo "No measured experiments yet; evidence compile skipped."
if [[ -f outputs/all_evidence.csv ]]; then
 python scripts/stage_all_artifacts.py || echo "Artifact staging requires review of evidence sources."
fi
echo "Finished foreground attempt. Check outputs/campaign/status.md and outputs/scorecard.md."
echo "This script does not publish to the Hub. For Codex: bash scripts/codex_start.sh"
