# Research execution changes

- RunPod bootstrap installs lightweight tooling; potentially conflicting author stacks are installed in isolated venvs.
- All full experiments are opt-in. The multi-paper orchestration refuses to overwrite results and reports all failure/blocked causes.
- Prior EST and TFN/MACE results are imported with hashes rather than relabeled as newly run measurements.
- Gradio, Modal and Hugging Face workflows are independent of whether a falsification succeeded.
- Source/official claim verifications are not inferred from code existing.

- 2026-12-07: Audited restored GSM8K sweep: six completed conditions, 64 shared questions, seed 10, block 32, two methods and three thresholds. Verified all raw hashes and rescored 384 predictions against pinned public GSM8K test parquet. Produced outputs/remasking_analysis/REPORT.md, CSV statistics, failure cases and PDF/SVG/PNG charts via scripts/analyze_recovered_remasking.py. No experiments repeated; no models downloaded or artifacts published. Verdict inconclusive for paper contradiction; tests 28 passed.

- 2026-12-07 execution resumed: registered 20-cell grid verified, six successful conditions skipped. scripts/resume_remasking_grid.py runs under tmux session remasking_resume with a process lock, immutable artifact checks, pinned weight hashes, raw result validation against pinned gold labels, unique failure attempts and per-cell campaign updates. New conditions use A40/torch 2.1.2 rather than historical Blackwell/torch 2.15; wall times must remain separated. Model and dataset snapshots restored without modifying the six successful cells. Test suite: 31 passed. Completion is determined by runs/resume_sweep_setup/status.json and the final run summary, not by launch.
