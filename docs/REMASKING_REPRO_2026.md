# NeurIPS 2026 — remasking-dLLM reproducibility campaign

**Paper:** [Re-evaluating Confidence Remasking in Masked Diffusion Language Models](https://arxiv.org/abs/2606.12232), arXiv:2606.12232.
**Original authors' code:** [stipefrkovic/remasking-dllm](https://github.com/stipefrkovic/remasking-dllm).
**Current scientific goal:** reproduce accuracy–NFE trade-offs between confidence-only unmasking (Fast-dLLM) and WINO under two block lengths; measure remask flip-flops; only then evaluate broader Saber/COVER/Dream extensions.

> The paper ALREADY reports weak remasking gains for shorter blocks under greedy decoding. Reproducing weak gains is **not** a new falsification. Any contradictory claim must be evaluated using comparable NFE budgets and independent prompt/model settings.

## Sources and what already exists

Before spending on Modal, inspect:
- `runs/campaign_remasking_gsm8k_sweep64_seed10/` and `outputs/remasking_analysis/` **if present locally on RunPod or in backups**. These paths are ignored by Git; their presence cannot be assumed from the GitHub checkout. Existing `scripts/resume_remasking_grid.py` and `scripts/analyze_recovered_remasking.py` document the restored 64-question sweep. Their protocol/outputs remain **separate** from this newly scripted study.
- `tasks/remasking.py` is the prior general paper evaluation runner; it already runs real `src/eval.py`.
- `scripts/remasking_repro.py` is the new audited, resumable official-code campaign.
- `tasks/modal_remasking.py` launches bounded, serial, **paid** Modal GPU jobs with immutable Hugging Face snapshots.
- `tests/test_remasking_repro.py` runs without GPU or model downloads.

Previously observed pinned upstream source commit: `6a646da4a1c1a8b4fe93289dc075ebcd3e6dd160` (confirmed an existing public commit).
Pinned GSM8K revision: `740312add88f781978c0658806c59bc2815b9866` (1,319 test questions).
**Model SHA:** obtain the *original* immutable LLaDA model revision from recovered `protocol.json` if available. If absent, explicitly resolve and freeze the currently used upstream revision; label the result as a new checkpoint-pinned study rather than the old run.

The official authors' `configs/llada/gsm8k/fastdllm.yaml` and `wino.yaml` both use the same `wino` decoder. Fast-dLLM has `threshold_back=0.0`, WINO `threshold_back=0.8`. The unmasking threshold is a different parameter and is swept over 0.5/0.6/0.7. Saber/COVER **do not** share this WINO threshold and are deliberately excluded from the initial matched threshold grid.

## Windows Codex + Modal setup (no paid GPU yet)

In PowerShell:

```powershell
cd E:\NeurlIPS2026-work
git pull origin main
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONWARNINGS = "ignore::DeprecationWarning:modal._utils.async_utils"
py -m pip install -U modal huggingface_hub pytest
py -m pytest -q tests/test_remasking_repro.py
py -m modal --version
py -m modal setup
```

Open your installed Codex app/CLI in the **already existing Codex session** with `E:\NeurlIPS2026-work` as its working directory. Do not have Codex run another copy of `codex` from inside itself. Read local `.agents/skills/modal/SKILL.md` before editing the Modal launcher.

To recover an already known pinned SHA, inspect `runs/campaign_remasking_gsm8k_sweep64_seed10/protocol.json` on the persistent RunPod drive/backup. If unavailable, in PowerShell query the current revision for a **new study**:

```powershell
$MODEL_SHA = py -c "from huggingface_hub import model_info; print(model_info('GSAI-ML/LLaDA-8B-Instruct').sha)"
$MODEL_SHA = $MODEL_SHA.Trim()
$MODEL_SHA
```

Do not substitute `main` for `$MODEL_SHA`, or accidentally record a model revision that differs from the original restored study.

Dry plan, zero GPU (4 paired pilot cells × 8 GSM8K questions each):

```powershell
py scripts/remasking_repro.py plan --phase pilot --samples 8 --model-revision $MODEL_SHA
py -m modal run tasks/modal_remasking.py --phase pilot --samples 8 --model-revision $MODEL_SHA
```

## Actual billed execution: pilot, audit, then small 5-seed batches

**Pilot:** 4 cells (seed 10 × BL 32/128 × Fast-dLLM/WINO, lambda=0.6), 8 real questions each. The snapshot download occurs first on a billed CPU function, then inference on an A100-80GB by default. Allow time and disk capacity for ~16 GB of model weights. Alternative GPU selection is available through `REMASK_GPU`, but do not change hardware mid-campaign without documenting it.

```powershell
py -m modal run tasks/modal_remasking.py --phase pilot --samples 8 --model-revision $MODEL_SHA --limit-conditions 4 --execute
py -m modal volume ls neurips-remasking-evidence
py -m modal volume get neurips-remasking-evidence /llada_pilot_n8 .\outputs\remasking_pilot
```

Review the returned upstream logs, four `condition.json` manifests, their hashes, paired accuracy and NFE **before** proceeding. The original paper is about trade-offs, not just accuracy.

**Reduced-scale five-seed campaign:** 5 inference seeds (10–14) × two block lengths (32,128) × two methods × three thresholds (0.5, 0.6, 0.7) = **60 real evaluations**. At 64 GSM8K questions per cell: 3,840 generations, **not** a full-dataset reproduction. Each invocation is capped to 1–8 NEW cells, sequentially on one GPU; output Volume is persistent.

```powershell
py scripts/remasking_repro.py plan --phase five-seed --samples 64 --model-revision $MODEL_SHA
py -m modal run tasks/modal_remasking.py --phase five-seed --samples 64 --model-revision $MODEL_SHA --limit-conditions 4 --execute
py -m modal volume ls neurips-remasking-evidence
```

The same `--execute` invocation can be repeated after reviewing a batch; it verifies and skips completed cells. **Explicit approval is required before spending credits on the complete 60-cell campaign.** The 4-cell example is only an initial bounded batch; do not loop it automatically without checking real runtime/cost and correctness.

Full GSM8K test coverage is 1,319 questions per cell (`--samples 1319`), vastly more expensive. If you perform it, use a distinct output directory/scope, do not mix it with the 64-question evidence, and require explicit cost approval.

## Direct GPU-host fallback (RunPod A40/A100, no Modal SDK needed)

Use an isolated Python 3.11 environment with the authors' pinned `requirements.txt`, exact original checkout commit, and *already downloaded* SHA-pinned model/dataset snapshots. On the GPU host, after verifying the checkpoint and source:

```bash
python scripts/remasking_repro.py plan --phase pilot --samples 8 --model-revision MODEL_SHA
python scripts/remasking_repro.py run --phase pilot --samples 8 \
  --model-revision MODEL_SHA --source-commit 6a646da4a1c1a8b4fe93289dc075ebcd3e6dd160 \
  --vendor /workspace/NeurlIPS2026-work/vendor/remasking-dllm \
  --model-snapshot /cache/hf/hub/models--GSAI-ML--LLaDA-8B-Instruct/snapshots/MODEL_SHA \
  --dataset-snapshot /cache/hf/hub/datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866 \
  --out /workspace/NeurlIPS2026-work/runs/remasking_repro_pilot --limit-conditions 4 --execute
```

These are example paths: replace them with **actual existing SHA-pinned directories**. Do not point to a synthetic filename or a different model revision. `run` is safe/dry by default unless `--execute` is present.

## What is actually saved for every official evaluation

Each `runs/remasking_*/<cell_id>/` contains:
- `effective_config.yaml` — exact authors' evaluation configuration with model/dataset snapshots and settings.
- `run.json` — exact command, runtime environment revisions, UTC times, subprocess return code.
- `full.log` — authentic stdout and stderr, including errors.
- `results.jsonl` — per-question responses, correctness, forward-pass steps/NFE from official code.
- `flipflop.jsonl` — for WINO only: genuine per-token reacceptance events, whether a remasked token returned to its previous value, position and number of remasks.
- `condition.json` — integrity manifest with SHA-256 for each output.

The runner independently re-evaluates correctness against the **pinned GSM8K gold parquet** via the authors' own answer extractor. It requires a clean exact upstream commit. A failed/interrupted condition is **preserved and blocks silent overwrite**. Review the failure and resume safely in a new run namespace; do not delete results to hide failure.

After a run, the runner creates:
- `protocol.json`: immutable research design with all cells, source and snapshot revisions.
- `summary.json`: coverage and result records.
- `conditions.csv`: measured accuracy and mean NFE for each condition.
- `paired.csv`: per-condition WINO-only wins, Fast-dLLM-only wins, accuracy delta and extra NFE on **the same indexed questions and seed**.
- `mechanism.csv`: genuine WINO reacceptance events and flip-flop frequency.

**Interpretation:** five inference seeds probe stochasticity while using the **same pretrained model**. They are NOT five independently trained LLaDA weights. For formal claims, estimate uncertainty across questions and seeds, and compare accuracy–NFE Pareto frontiers; do not interpret a single seed/pilot as a robust falsification. Keep blocks, thresholds, prompt template, dataset, checkpoint, and NFE accounting matched.

## Scientifically useful extensions (only after the primary comparison)

- Run Saber and COVER under their **own official YAML configs**. The CPU runner supports them with `--methods saber cover` (20 five-seed cases, no arbitrary WINO lambda). The Modal launcher is currently restricted to Fast-dLLM/WINO so that no extra GPU cost is started accidentally.
- Add Dream-v0-Instruct-7B as an explicitly separate revision-pinned experiment. The direct host runner supports `--model dream`; the Modal entrypoint is intentionally scoped to LLaDA until the custom Dream model imports are tested.
- Under non-greedy decoding, evaluate diversity, flip-flop rates and forward-pass budgets. These are new protocols, not equivalent to the paper's greedy result.
- Add controlled error-correction probes under sampled/unmasking-policy perturbations; these require separately registered configs and explicit correctness metrics.
- If an author replies with a canonical exact setting, record that response as a protocol amendment and compare against the original frozen plan.

## Publication gates

Never copy private recovered HF caches, private model snapshots, tokens, user paths or personal author mail into a public repo. Publish only validated, appropriately licensed measurement summaries and redacted genuine logs. For the hackathon, the scientific classification must be **reproduced, contradicted or inconclusive** according to the actual registered claim; the paper's own acknowledged failure mode is not automatically a novel falsification.

The current scripts have no evidence of completing a new remasking campaign until an actual `run --execute` succeeds and `summary.json` records it. All new code paths default to safe dry-run.

## Native PowerShell wrapper for Codex

The wrapper `scripts/remasking_modal.ps1` automatically uses `py -m modal`, sets
UTF-8/warning environment variables, tests the local CLI, and keeps paid
execution behind `-Execute`. It is preferred on the user's Windows PC:

```powershell
cd E:\NeurlIPS2026-work
git pull origin main
.\scripts\remasking_modal.ps1 -Mode preflight -ModelRevision $MODEL_SHA

# Dry preview of Modal 4-cell 8-question pilot:
.\scripts\remasking_modal.ps1 -Mode pilot -ModelRevision $MODEL_SHA

# BILLED. Run only after approving the L4/A100 budget:
.\scripts\remasking_modal.ps1 -Mode pilot -ModelRevision $MODEL_SHA -Execute

# BILLED, bounded to 4 new conditions; repeat only after reviewing results:
.\scripts\remasking_modal.ps1 -Mode five-seed -ModelRevision $MODEL_SHA -Samples 64 -LimitConditions 4 -Execute

# Read-only output listing:
.\scripts\remasking_modal.ps1 -Mode volumes
```

All GPU jobs run remotely on Modal, not on the Windows machine. The wrapper
does not implicitly request paid GPU resources, rerun a completed cell, or
submit anything to Hugging Face.

## Statistical analysis after downloading evidence

The additional read-only `scripts/remasking_statistics.py` reproduces Wilson
intervals on each measured condition, five-inference-seed group summaries,
paired WINO-minus-Fast-dLLM accuracy/NFE deltas, and a **nested bootstrap**
that resamples both inference seeds and matched questions (default 3,000
bootstrap draws, frozen RNG seed). It also identifies observed
accuracy–mean-NFE Pareto nondominated settings **only when all five seeds
are present**, without interpolation or claiming formal significance.

From a GPU host or Windows after `modal volume get`, with the actual
campaign folder downloaded locally and its `protocol.json` intact:

```powershell
py scripts/remasking_statistics.py --in-dir .\outputs\remasking_pilot\llada_pilot_n8
```

Check the actual download directory name before invoking. The command writes
a distinct `analysis/` directory and never overwrites a previous analysis.
Outputs: `analysis.json`, `REPORT.md`, `by_seed.csv`,
`frontier.csv`, and `paired_bootstrap.csv`.

The *first 64 GSM8K questions* and five inference seeds do not establish the
paper's full-test accuracy. Multi-setting comparisons must be interpreted
with the actual NFE budget, not only with accuracy percentages.
