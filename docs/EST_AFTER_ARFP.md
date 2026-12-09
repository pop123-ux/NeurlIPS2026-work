# EST after ARFP: strict claim-completion and raw-audit gates

**Official record**: https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/papers/viewer/default/train?p=0 (row 2505.23086). The registered claim targets **Table 5**, L=1 and 3-/10-fold rotational symmetry, comparing EST vs degree-1 TFN/MACE at the same task/protocol. Reported: EST 100.0 ± 0.0%, TFN/MACE 50.0 ± 0.0% on relevant symmetry cases. EST 100-fold is an informative extension; it alone does not close the registered comparative claim.

## Evidence currently available (not fully audited)

- The separate supplied `EST_Modal_Verified_Reproduction_Audit.md` claims 15 actual Modal EST fits, 3 symmetry orders × 5 training seeds, 100% in-sample, 5/5 numerical unit tests, 15 checkpoints, and benchmark subprocess success.
- The **raw archive is not attached to this reconstruction** and has not been independently checked here. An audit memo is not equivalent to examining the actual raw logs, checkpoint files and source hashes.
- The Modal archive specifically lacks TFN/MACE baselines. There may be *earlier* TFN/MACE results on RunPod, but those are not to be relabeled Modal results.

## Run order after AIT/ARFP

1. Retrieve the exact Modal ZIP and independently check archive CRC, SHA256, every expected 15 checkpoints, every training record, all test logs and actual process exit codes. Verify the source ZIP hash and paper version/table index. If information is missing, mark only the verifiable subset; do not infer missing logs from audit text.
2. Run *matched* degree-1 TFN/MACE using source-pinned authentic GNN layers and identical input graph generator, readout, training length, optimizer, seeds and data phase as EST; inspect scientific parity with author Table 5. Existing `tasks/est_baselines.py` uses a pinned independent implementation and is not the authors' unreleased exact TFN/MACE setup.
3. On Modal, run a small pilot with both baselines, inspect nontrivial logit margins rather than treating floating-point argmax ties as meaningful 100%; then 5 independent training seeds across 3- and 10-fold cases. Only compare runs with matching graph/task conditions.
4. Report original author accuracy, our EST 5-seed measurements, our independent TFN/MACE baseline, numerical tests and caveats side by side. Keep in-sample two-graph limitations explicit. A full scientific comparison is not verified until all three rows and underlying raw evidence are reviewed.
5. Keep 100-fold symmetry, grid-resolution sensitivity and self-only cross-orientation attention ablations as **extensions**, not substitutes for Table 5.

**No new EST run was executed while preparing this ARFP reconstruction.**
### Read-only raw archive inspector

```bash
python scripts/audit_est_modal_raw.py \
  --archive inputs/est_modal_5seed_results.zip \
  --private-author-source inputs/est_expressiveness.zip \
  --output outputs/est_raw_audit_dec09.json
```

The script verifies source hashes where available, ZIP CRC, expected checkpoint count, and accessible raw result records. It intentionally marks per-run training histories, numerical unit tests and subprocess exit-code claims **unverified** until the original logs are independently read. A partially verified archive is not the full comparative claim.
