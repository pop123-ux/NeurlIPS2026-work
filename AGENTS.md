# Codex Research Agent Instructions — NeurIPS 2026

This repository supports actual paper reproduction and falsification, not a demonstration.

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

## Codex first prompt
"Read AGENTS.md and docs/CAMPAIGN.md; run tests; audit the campaign plan; fix any blocking issues; then execute the fastest real pilot jobs with logs and explicit evidence provenance. Never report simulated results as reproduced."
