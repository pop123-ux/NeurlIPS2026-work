# NeurIPS 2026 — Reproduction, Falsification & Open-Artifacts Lab

**Status: research infrastructure; not a claim of successful reproduction or falsification.**

Grounded in the [research shortlist spreadsheet](https://docs.google.com/spreadsheets/d/1BjQUJDHowUeom576-qaZ39J0P_KkAVMwz8Ue5AEVHKg/edit) (7 rows / 6 distinct candidates). Work on all candidates, but **submit at most five papers**. Original source typos, duplicates, and uncertain code releases are documented in catalog/papers.json.

## Quick start on RunPod JupyterLab

Open JupyterLab Terminal in a persistent /workspace volume and run:

    cd /workspace
    git clone https://github.com/pop123-ux/NeurlIPS2026-work.git
    cd NeurlIPS2026-work
    python -m pip install -e '.[research,dev]'
    python -m pytest -q
    n2026 catalog
    n2026 claims

Do not install multiple conflicting legacy PyG/CUDA dependency stacks into the same environment. Use a separate Python 3.11 venv for EST, and a separate environment for diffusion LMs. See docs/RUNPOD_SETUP.md.

**JupyterLab GUI:** open [`notebooks/00_research_control_center.ipynb`](notebooks/00_research_control_center.ipynb) to inspect the six-paper catalog, live-claim instructions, missing inputs, RunPod GPU, and executable dry-run commands.

## Actual experiment entrypoints (dry run unless you request execution)

    n2026 run est -- --archive inputs/est_expressiveness.zip --device cuda
    n2026 run remasking -- --model llada --benchmark gsm8k --block-lengths 32 128
    n2026 run nbdiff -- --prompts inputs/nbdiff_prompts.jsonl
    n2026 run ctc -- --predictions inputs/paired_ctc_ce.jsonl
    n2026 run arfp -- --measurements inputs/arfp_evaluation.jsonl --threshold 0.4 --encoder-name verified_encoder
    n2026 run disentangle -- --decoder inputs/decoder.pt --latent-codes inputs/latents.npy

To perform a real run, use the direct entrypoint with --execute, or invoke n2026 run PAPER --execute -- [flags]. Heavy models and third-party code require appropriate hardware, licensing and trust decisions.

## Award strategy

- **Best falsification:** a precise registered claim, five independent seeds, matched baselines, full logs, negative controls and a genuinely contradictory measurement. Numerical ties and proxy experiments do not qualify.
- **Open artifact:** reusable, evidence-backed benchmark datasets/tools/interactive diagnostics derived from runs (not just an unsupported dashboard).
- **Best Reproduction on Modal:** development may run on RunPod, but the qualifying experiment must **actually execute on Modal** and publish logs, code, environment and agent trace. See docs/AWARD_STRATEGY.md.
- **Community choice:** clear Gradio Space with interactive comparisons, limitations and verified provenance; no unpublished or invented results.

## Crucial restrictions

The author's EST Table 5 experiment is a **two-example in-sample orientation-fit task**, not a held-out molecular prediction benchmark. Junyi's supplied ZIP is separately held by the project owner; it is **not committed or republished** here. Likewise never upload face photographs, secrets, proprietary checkpoints, authentication tokens, personal data or private email attachments to public Spaces.

Official eligibility is checked programmatically with the dataset Neurips-2026-MLIntern-Repro/papers. The entry written as 2606.1223 in the sheet appears to mean **2606.12232**; this correction is explicit and must be confirmed against the official list before submission.

## Repository map

- catalog/papers.json — exact source row mapping, titles, code-release status and proposed experiments
- research/claims.py — live official claim/eligibility retrieval; no speculative claim substitutions
- tasks/ — source-grounded runners for each of the six paper candidates
- scripts/ — experiment aggregation, Space preparation, prepublication validation
- spaces/evidence_explorer/ — evidence-driven Gradio interface
- docs/ — experiment priorities, RunPod environments, Modal and submission requirements
- runs/ — local ignored measured outputs, checkpoints and logs

**Do not publish without reviewing licensing, evidence quality and private information.**

## One-command experiment campaign (recommended)

    bash scripts/runpod_bootstrap.sh
    python scripts/campaign.py preflight
    python scripts/campaign.py run --profile pilot --execute
    python scripts/campaign.py run --profile full --execute
    python scripts/campaign.py report
    python scripts/compile_evidence.py

Or use bash scripts/one_click_runpod.sh pilot for setup + ready tasks + report. Consult AGENTS.md to use Codex CLI (`bash scripts/install_codex.sh`, then `bash scripts/codex_start.sh`). Actual model-specific prerequisites and their independent environments are described in docs/CAMPAIGN.md. Full takes substantially more compute, runs jobs sequentially and may be blocked by missing official checkpoints.


## ARFP falsification and PRISM workflow track

New evidence-gated work for **Asymmetric Invertible Threat** (2605.01217): [research protocol](docs/ARFP_FALSIFICATION_AND_WORKFLOW.md), [paired measurements auditor](tasks/arfp_evidence.py), [software-only tests](tests/test_arfp_evidence.py), and [PRISM Evidence Lab](spaces/arfp_evidence_lab/).

**Current status: blocked/inconclusive for reproduction.** Genuine author checkpoint, exact registered claim, licensed inputs, and experimental outputs are prerequisites. Existing PRISM simulation is educational rather than validated ARFP evidence. No claimed falsification, original model scores, identity images, secret keys or fabricated face data are included.

## AIT / ARFP — independent reconstruction and exact claim evaluation

The **official hackathon claim is Table 3 on LFW** (ARFP vs Chameleon/Fawkes after matched BINN, DiffPure, CycleGAN restoration). The previous similarity-threshold auditor is **not** an exact substitute for author-defined PSR = 100% − face-recognition accuracy.

- [Exact claim, original reported values, protocol, and limitations](docs/ARFP_REPRODUCTION_V2.md)
- [Independent PyTorch KMB/ARAT/ARR reference implementation](tasks/arfp_reference.py) — not the authors' unreleased TensorFlow code
- [Gated private-data trainer](tasks/arfp_train_independent.py) — no automatic data download or publication
- [Claim-exact Table 3 PSR auditor](tasks/arfp_table3.py) — needs genuine matched per-sample face-recognition correctness records
- [Software tests](tests/test_arfp_reconstruction.py) — synthetic tests do NOT establish paper reproduction
- [After AIT: EST raw-evidence and TFN/MACE completion plan](docs/EST_AFTER_ARFP.md)
- [Read-only EST raw archive checker](scripts/audit_est_modal_raw.py)

**State: not scientifically reproduced/falsified.** The paper's original checkpoint and exact author code have not been verified publicly; reconstruction code is independently authored. Existing PRISM remains an educational app unless measured evidence is supplied.

## EST Table 5 — Bash + Modal finishing campaign

The full claim requires **author-source EST (already run) plus matched TFN/MACE controls**, not EST-only training accuracy. See [the executable Bash guide](docs/EST_TABLE5_BASH_CAMPAIGN.md).

```bash
bash scripts/est_table5_pipeline.sh preflight
bash scripts/est_table5_pipeline.sh fetch-est
bash scripts/est_table5_pipeline.sh audit-est
# Paid GPU stages only after checking the raw EST archive:
bash scripts/est_table5_pipeline.sh pilot --execute
bash scripts/est_table5_pipeline.sh full --execute
bash scripts/est_table5_pipeline.sh fetch-baselines
bash scripts/est_table5_pipeline.sh report
```

The result checker distinguishes the exact **private EST author-code run** from independently matched but not author-exact TFN/MACE source implementations. It refuses to certify a report from incomplete raw evidence. The code is committed and tested locally; no Modal GPU tasks were launched by ChatGPT while writing it.
