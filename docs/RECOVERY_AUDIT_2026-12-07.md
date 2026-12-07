# Recovery audit — 2026-12-07

Phase 1 completed using the existing checkout; no experiments restarted, evidence deleted, or artifacts published. The user message ended at “Our pre”; subsequent instructions were not available.

## Repository and validation

- Branch: main; HEAD: 2100b5a. The latest five commits concern standalone Codex installation and nonrecursive execution safety.
- Initial working tree: only untracked neurips2026_work.egg-info/.
- Read AGENTS.md, CAMPAIGN.md, PAPER_PLANS.md, AWARD_STRATEGY.md and catalog/papers.json completely.
- `python -m pytest -q`: 28 passed in 0.53 seconds.
- Executed campaign status, preflight, full plan and pilot plan. Outputs are saved under outputs/recovery_audit/.
- GPU: NVIDIA A40, 46068 MiB, 0 MiB used at inspection.

## Restored evidence

- inputs/ is empty. Neither prior EST results archive nor the private author source archive is present. Catalog statements about previous five-seed results cannot be verified from this checkout.
- runs/ contains six blocked campaign records and two failed remasking attempts; no completed campaign entries. Both failures occurred before inference (return code 1, approximately 3.4 seconds).
- Both upstream logs report HF_HUB_ENABLE_HF_TRANSFER=1 with the hf_transfer package missing. A retry can use the standard downloader via a process-scoped HF_HUB_ENABLE_HF_TRANSFER=0 after protocol preparation.
- Existing protocol.json files are configuration artifacts, not successful measured results.
- vendor/ contains only remasking-dllm, clean at commit 6a646da4a1c1a8b4fe93289dc075ebcd3e6dd160.
- outputs/ contained no recovered experiment results before this audit. File hashes for restored runs, inputs and vendor files (excluding Git internals) are saved in outputs/recovery_audit/restored_sha256.json.

## Execution and scientific blockers

1. Preflight marks remasking READY based on environment/CUDA checks, but misses the download configuration failure. This does not establish operational readiness.
2. The documented retry uses the same run ID, while tasks/remasking.py refuses an existing output directory. Preserve old attempts and use a new attempt directory or implement explicit attempt-aware recovery before retrying.
3. Remasking records the upstream Git commit, but its model and dataset references are not pinned to immutable revisions. Pin both and retain effective configs, per-sample generations and timing/NFE results before claiming reproducibility.
4. The full remasking plan is 40 evaluations; its seeds are inference RNG seeds on the same pretrained weights, not fresh model initializations. A valid pilot must precede full execution.
5. EST requires restoring measured archives first, then importing with provenance rather than retraining. Exact author verification and baselines also require the private source archive and environment.
6. NBDiff lacks prompts and its environment; CE/CTC and ARFP lack real paired measurements; dSprites and decoder diagnostics lack their required inputs/environments. Remote-code and decoder trust settings remain explicit prerequisites.
7. Six distinct papers are catalogued; no submission selection or official eligibility verification was performed. At most five may be selected. Modal qualification remains outstanding.

No reproduction or falsification result was produced by this audit. Existing failure logs and state were preserved. Immediate continuation is to repair remasking provenance/retry handling and perform a sequential pilot, while recovering prior EST archives; do not launch the full campaign based solely on READY output.


## Backup restoration update

The user supplied neurips_results_backup.tar.gz after the initial audit. Restored its runs/ and outputs/ after validating archive paths/types. Archive SHA256: 69c8602f132b7a1c2cf30a87e93528fa3d686642f5c5425641bb0b39aa356ca8. The original archive and staged extraction remain local.

The recovered state records completed EST import (165 evidence rows), remasking pilot (four conditions with 16 samples each), and independent dSprites VAE pilot. Completed-state output hashes and all four remasking per-condition file hashes matched. A larger GSM8K sweep is also restored but has not yet been scientifically audited. Hash agreement verifies archive consistency, not experimental validity.

Conflicting fresh-pod campaign and remasking pilot directories were preserved intact under outputs/recovery_audit/pre_restore/. Restored state retains the fresh-pod full-remasking failure as an additional entry. No prior evidence was deleted. Tests after restoration: 28 passed. No restored scripts or agent traces were executed or read. No uploads occurred.

This supersedes the initial finding of no recovered completed results. inputs/ remains empty: the backup contains results, not original EST ZIPs, model weights or datasets. Recovered remasking artifacts include immutable model/dataset snapshot references; inspect those and the saved runner patch before new execution rather than repeating the failed fresh-pod command. Detailed restoration verification is in outputs/recovery_audit/restore_verification.json.
