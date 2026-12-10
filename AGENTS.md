# Codex Research Agent Instructions — NeurIPS 2026

This repository supports actual paper reproduction and falsification, not a demonstration.

## CRITICAL: RunPod + Codex execution safety

- **NEVER call `codex`, `codex exec`, `scripts/codex_start.sh`, `scripts/install_codex.sh`, or any command that launches another agent FROM INSIDE the current Codex conversation.** This causes nested execution and failed namespace / approval requests on RunPod.
- **NEVER invoke `scripts/codex_capture.sh` with a prompt.** The previous wrapper was broken; it has been replaced with a nonrecursive existing-session exporter.
- To carry out a user instruction, use the CURRENT Codex agent's normal shell/editor tools and invoke only the Python campaign subprocesses.
- For trace capture, Codex CLI saves real event logs locally under `~/.codex/sessions`. From a normal shell, run `python scripts/codex_export_session.py --list` then `python scripts/codex_export_session.py`. Exporting a trace NEVER starts Codex.
- The active agent must never ingest or print its entire own session JSONL: it can contain personal or private data and cause recursive context growth. Export the original file locally, then review and redact it before any publication.
- If tools fail with `bwrap: No permissions to create a new namespace`, report the kernel/container sandbox issue rather than trying to bypass it through nested Codex. In an isolated user-controlled pod the operator may explicitly launch Codex unsandboxed from the OUTER shell using `N2026_UNCONFINED_CODEX=1 bash scripts/codex_start.sh`, but only after reviewing the loss of filesystem/network isolation.
- Do not silently modify `~/.codex/config.toml`, disable system protections, or grant broad command approvals.

## Priorities
1. Inspect catalog/papers.json, docs/CAMPAIGN.md, docs/PAPER_PLANS.md and docs/AWARD_STRATEGY.md.
2. Run python -m pytest -q; python scripts/campaign.py status; python scripts/campaign.py plan --profile pilot.
3. Research six distinct papers; only select at most five eligible papers for submission.
4. Use original paper code and real public data. Pin exact source commits and revisions. No fake checkpoints, experiments, dates, claims, metrics or publications.
5. Develop on RunPod, but execute a qualifying reproduction on Modal for Best Reproduction.
6. Each run must preserve settings, seeds, exact commands, full logs, source and model versions, raw per-sample results, checkpoints where allowed, negative controls and errors.
7. First run pilot, then full after verifying scientific validity and dependencies. Favor reusing completed measured evidence over retraining.
8. Build Hugging Face Spaces using measurements only. Never publish without explicit user action.

## Important limits
- EST Table 5 has only two training graphs, and reported accuracy is in-sample, not generalization. Prior 5-seed matched EST/TFN/MACE runs largely confirmed the claim. Floating point argmax ties are not meaningful baseline success.
- Remasking paper already acknowledges limitations. Showing an acknowledged failure is not automatically falsification.
- CTC/CE, ARFP and disentanglement lack some authors' model code/checkpoints. An evaluation adapter is not a full reproduction.
- A theoretical equivalence cannot be refuted by an approximate Jacobian diagnostic without establishing theorem assumptions.
- Do not expose private author ZIP, face photos, tokens, private emails or raw sensitive logs in public repositories.
- Preserve the exact official falsification criterion for every submitted paper; report deviations in a separate extension.
- Five truly fresh model seeds must correspond to five fresh model initializations.
- Keep GPU memory use sequential by default. Don't silently overwrite a completed run or claim a skipped run succeeded.

## Coding instructions
- Python 3.11 for author stacks. Install isolated environments under /workspace/.venvs.
- Every expensive script should be dry-run by default or require --execute.
- Add no-GPU tests to verify scheduling, source checks, result parsers and security controls.
- Work within the existing repo. Don't remove source files or discard valid previous results.
- Mark outputs completed, failed, blocked or skipped clearly and permanently; preserve error logs.
- Keep a human-readable research log. Check reproducibility before making scientific claims.
- For release, inspect exact metrics and redact private files before Hub upload.

## Codex first prompt — paste directly into the ALREADY OPEN Codex interface
"Read AGENTS.md and docs/CAMPAIGN.md; run tests; audit the campaign plan; fix any blocking issues; then execute the fastest real pilot jobs with logs and explicit evidence provenance. Never report simulated results as reproduced."

## Official Modal skill — required for Modal operations

The project's local Windows agent may have the official skill installed at
`.agents/skills/modal/SKILL.md` (created with `modal skills install`).
**Read that exact local file, plus relevant references, before editing/running
`tasks/modal_est.py`, `tasks/modal_est_baselines.py`,
`tasks/modal_arfp.py`, or any other Modal SDK code.** Do not assume the
repository includes the local `.agents` contents.

On Windows, if `modal skills install`/ `update` reports Unicode
`charmap codec can't encode` and missing documentation resources, set Python
UTF-8 mode in the PowerShell session and retry:

```powershell
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
modal skills update -y
modal --version
modal skills show
Get-Content .\.agents\skills\modal\SKILL.md -Encoding utf8 -TotalCount 80
```

This error is a **partial documentation download** problem, not a successful
verification of 171/171 resources. `--no-docs` is a fallback for an
undamaged core skill, not a fix for missing version-aligned references.
Check the installed skill version against `modal --version`; use Modal's
official CLI `--help` and current documentation for any unsupported feature.
Avoid storing private author ZIPs in the repository or publishing checkpoints.

For the EST Table 5 campaign, first perform preflight, retrieve the existing
author-source EST Modal archive and audit raw evidence. Only then run
cost-incurring TFN/MACE pilots/full five-seed comparisons with explicit
user-approved execution. Maintain the in-sample, author-code-vs-independent-
baseline distinction in all reports. The Modal skill does not itself provide
the credentials or private volumes to execute a cloud run.

## Remasking-dLLM reproduction — official-source campaign

Read `docs/REMASKING_REPRO_2026.md`, `scripts/remasking_repro.py`,
`tasks/modal_remasking.py`, and `tests/test_remasking_repro.py` before
starting any new remasking evaluation.

- Audit the preserved older RunPod remasking evidence first, if its archives
  are accessible; `runs/` is gitignored and cannot be inferred from GitHub.
- Source pin: `stipefrkovic/remasking-dllm@6a646da4a1c1a8b4fe93289dc075ebcd3e6dd160`.
  Preserve exact LLaDA model revision from the restored protocol when known.
- Start with CPU-only unit tests and dry plans, followed by at most **four**
  eight-question pilot cells on Modal after cost authorization.
- Only consider the 60-cell five-seed reduced-scale grid after pilot metrics,
  paired sample accuracy, forward-pass NFEs and WINO flip-flop logs are reviewed.
  A sample size of 64 is NOT a full GSM8K reproduction.
- The Modal launcher is capped to 1–8 NEW GPU cells per invocation, never
  auto-loop the complete campaign. The `--execute` flag is mandatory for GPU.
- Fast-dLLM is the authors' `wino` decoder with `threshold_back=0.0`;
  WINO uses `threshold_back=0.8`. Saber/COVER do not share lambda sweeps.
- Use the existing **local** Modal agent skill before SDK changes; the local
  Windows CLI is `py -m modal` if `modal.exe` is absent from PATH.
- NEVER claim a new remasking reproduction or falsification based only on
  committed scripts, recovery manifests, or the authors' already documented
  weak short-block gains.
- Do not invoke a new Codex agent from inside Codex; operate with the existing
  agent, shell, files and approval controls.
