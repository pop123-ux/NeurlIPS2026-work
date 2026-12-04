# Best Reproduction on Modal — real execution, not a RunPod proxy

Modal is explicitly required for the Best Reproduction award. This template actually sends the official EST author's benchmark to a Modal L4 GPU. It has not been run on Modal in this ChatGPT session.

    pip install 'modal>=1,<2'
    modal setup
    modal volume create neurips-est-private-inputs
    modal volume put neurips-est-private-inputs inputs/est_expressiveness.zip /est_expressiveness.zip
    modal run tasks/modal_est.py
    modal volume get neurips-est-repro-output est_modal_5seed_results.zip outputs/est_modal_5seed_results.zip

Review user permissions for the privately emailed ZIP. The Modal volume is not a public release. The resulting ZIP should be scrubbed and bundled with the complete script, exact environment, raw logs, measured vs reported values, verdict and an agent-session trace uploaded to a Hugging Face dataset.

**Scientific boundaries:** No independent held-out set exists in Table 5. The 100% metric is training accuracy on two fixed orientations. The exact user-provided EST author files must be uploaded separately; this repository intentionally does not distribute them.

**Computing:** image uses Python 3.11, Torch 2.4.0, e3nn 0.5.7, PyG 2.6.1. Real GPU compatibility and package pinning should be verified before an award submission. All source-dependent results must include exact versions/commit hashes and every failed or successful run.

**Award compliance:** One public Space per paper, code, environment, measured results, reference numbers, logs, verdict and agent trace. RunPod results alone cannot satisfy the Modal award.
