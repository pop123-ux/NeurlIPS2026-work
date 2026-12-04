# Research execution changes

- RunPod bootstrap installs lightweight tooling; potentially conflicting author stacks are installed in isolated venvs.
- All full experiments are opt-in. The multi-paper orchestration refuses to overwrite results and reports all failure/blocked causes.
- Prior EST and TFN/MACE results are imported with hashes rather than relabeled as newly run measurements.
- Gradio, Modal and Hugging Face workflows are independent of whether a falsification succeeded.
- Source/official claim verifications are not inferred from code existing.
