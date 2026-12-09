# PRISM Evidence Lab — ARFP 2605.01217

Open workflow / attack-audit explorer. **No ARFP reproduction evidence is bundled** until actual author-model data have been validated; the existing PRISM educational simulation is not an original-method reproduction.

Install: `pip install -r spaces/arfp_evidence_lab/requirements.txt`  
Run: `python spaces/arfp_evidence_lab/app.py`

After completing the evidence protocol and manually reviewing privacy/provenance, copy a **sanitized aggregate** `summary.json` from `tasks/arfp_evidence.py` into `spaces/arfp_evidence_lab/evidence/summary.json`. The app charts only source measurements and never generates placeholder outcomes.

See `docs/ARFP_FALSIFICATION_AND_WORKFLOW.md`. Public hackathon submission needs an end-to-end rerun script, exact environment, real logs (including failures), reference numbers, verdict and raw redacted agent trace.
