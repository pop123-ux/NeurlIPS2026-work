# Fast, resumable RunPod research campaign

### One-time setup
    cd /workspace
    git clone https://github.com/pop123-ux/NeurlIPS2026-work.git
    cd NeurlIPS2026-work
    bash scripts/runpod_bootstrap.sh
    python scripts/campaign.py preflight
    python scripts/campaign.py plan --profile pilot

### Minimal GPU schedule
    python scripts/campaign.py run --profile pilot --execute
    python scripts/campaign.py report

### Five-seed campaign
    python scripts/campaign.py run --profile full --execute
    python scripts/campaign.py report

- This runner does not create missing official model checkpoints. It reports blocked jobs with actionable requirements and never makes up results.
- It runs one GPU-consuming job at a time to avoid GPU-memory contention, skips completed jobs, and supports --only and --budget-minutes (checked between jobs).
- The pilot uses original code on real inputs but may be too small to verify statistical claims; label smoke tests and pilots.
- Full includes five-seed DLM evaluation, author EST experiment if prior results not imported, EST mechanisms, and genuine input-based evaluation for the other three candidates.
- Previous EST and TFN/MACE archives can be imported without retraining: copy to inputs/ as specified below.
- All author-specific dependencies are in isolated Python 3.11 environments created with scripts/install_paper_env.sh.
- The controller checks source files and distinct input requirements before executing.
- By default it will not silently install untrusted model code, consume cloud resources without --execute, or upload data to the Hub.
- RunPod is not Modal. Best Reproduction requires separately executing the qualifying Modal job.

### Required local files (ignored by Git)
    inputs/est_expressiveness.zip
    inputs/EST_Author_5Seed_Results.zip
    inputs/EST_TFN_MACE_5Seed_Results.zip
    inputs/nbdiff_prompts.jsonl
    inputs/paired_ctc_ce.jsonl
    inputs/arfp_evaluation.jsonl
    inputs/decoder.pt
    inputs/latents.npy

The source spreadsheet has seven entries representing six unique arXiv papers. Submit at most five official eligible papers.

### Per-paper environments
    bash scripts/install_paper_env.sh core
    bash scripts/install_paper_env.sh est
    bash scripts/install_paper_env.sh remasking
    bash scripts/install_paper_env.sh nbdiff
    bash scripts/install_paper_env.sh disentangle

Environment path /workspace/.venvs. Source requirements are installed from the official repositories. Do not mix legacy CUDA wheels inside a single Python environment.

### Codex CLI — important RunPod fix

**Do not spawn a Codex process from inside Codex.** The old capture-script version invoked `codex exec --sandbox workspace-write` and failed in RunPod's restricted user namespace, then recursively tried to invoke another capture. The updated capture command only copies an already-recorded CLI session.

From an OUTER JupyterLab terminal:

    cd /workspace/NeurlIPS2026-work
    git pull --ff-only
    bash scripts/codex_start.sh

Paste the research prompt into that single Codex session. Do not execute `codex_capture.sh` with a prompt.

**If bwrap sandboxing fails even for ordinary commands inside Codex**, leave the interactive UI and launch again from a normal terminal with an explicit unsandboxed opt-in ONLY on a trusted isolated pod without unrelated credentials:

    N2026_UNCONFINED_CODEX=1 bash scripts/codex_start.sh

The unsandboxed mode removes Codex's filesystem/network sandbox. Keep manual review and external isolation; avoid persistent access to personal accounts, tokens and sensitive data.

After completing a real session, to export the private trace WITHOUT spawning another Codex:

    python scripts/codex_export_session.py --list
    python scripts/codex_export_session.py

These are local raw transcripts. Redact and inspect before including any session trace in a public HF dataset.

### Codex CLI
    bash scripts/install_codex.sh
    bash scripts/codex_start.sh

Codex should use AGENTS.md and preserve scientific provenance. Never spawn a second Codex inside an active session. Use the existing-session exporter instead of the old recursive capture technique.

### Artifacts
    python scripts/artifact_pipeline.py prepare --paper-id 2505.23086 --evidence-csv outputs/est_evidence.csv
    python scripts/artifact_pipeline.py verify --paper-id 2505.23086

Publishing is intentionally opt-in. The full public Space requires reviewed evidence, raw logs, verdict and an agent trace, not just a chart.

### Failure recovery
    python scripts/campaign.py status
    python scripts/campaign.py run --profile pilot --execute --retry-failed

Each job has a stable ID from its parameters, stdout and stderr logs, and a status entry. Do not delete completed evidence to change a headline.

### Real dSprites VAE test
    python scripts/fetch_dsprites.py
    bash scripts/install_paper_env.sh disentangle
    python tasks/disentangle_vae.py --dataset inputs/dsprites.npz --profile pilot --execute
The pilot fits 4 real beta-VAEs; full fits 40 models across beta and five seeds. These are independently implemented tests, not the paper's exact reported AAS or architecture.
