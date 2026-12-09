# Reproduction evidence

See [EST Table 5, 2026-12-09](est_table5_20261209/REPORT.md) for the audited measurements, interpretation and limitations. The adjacent CSV and JSON files are suitable inputs for a submission Space. The `raw/` directory contains measured histories, logits, subprocess records, environment manifests and reviewed logs.

The original Modal ZIPs and checkpoints remain private; the author's source archive is not included here. Archive hashes in the report identify the audited private inputs. The measured JSON and logs can be re-exported from the three local archives using `python scripts/export_est_table5_evidence.py`; the comparison can be regenerated with `scripts/est_table5_report.py`. Read the report before interpreting accuracy, since argmax ties affect the two-example task.
