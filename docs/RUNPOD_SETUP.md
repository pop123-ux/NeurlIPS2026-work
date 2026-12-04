# RunPod JupyterLab — reproducible project setup

1. Provision a GPU pod with persistent /workspace storage. Choose an image supporting Python 3.11; check GPU memory before 7B/8B models (16 GB is borderline for fp16 weights; more headroom is desirable).
2. Open JupyterLab > Terminal, change to /workspace and clone this private repo with an authorized GitHub connection. Never paste long-lived tokens into notebooks or saved shell history.
3. Create and activate a virtual environment:

       python3.11 -m venv .venv
       source .venv/bin/activate
       pip install --upgrade pip
       pip install -e '.[research,dev]'
       python -m pytest -q
       n2026 catalog
       n2026 claims

4. Confirm the official claim record for each candidate. Unknown/absent IDs cannot be submitted as eligible papers. Keep source record and PDF/commit hashes.
5. Put inputs and downloaded checkpoints under inputs/ and vendor/ (ignored by Git). Keep separate environments for author EST (torch 2.4/e3nn 0.5.7/PyG 2.6.1), remasking (paper requirements), NBDiff (transformers 4.53.2 and trust_remote_code), and CTC/disentanglement probes.
6. Always start with the dry-run commands. Run the smallest legitimate smoke test, then pre-register five seeds and the metric/criterion before longer jobs.
7. Copy completed measurements to persistent storage immediately. The runs/ folder is excluded from Git intentionally; attach clean, public-friendly artifacts to a Hugging Face dataset/Space only after manual inspection.

### Author EST input

Place the original est_expressiveness.zip from Junyi An under inputs/. It is not uploaded to this repository. Install the package's original requirements in an isolated venv. Example:

       python tasks/est.py --archive inputs/est_expressiveness.zip --device cuda --with-tests
       python tasks/est.py --archive inputs/est_expressiveness.zip --device cuda --with-tests --execute

The default is five training seeds 0–4 for n=3,10,100. These are in-sample fits. To test untouched seeds 10–14, use a separately controlled variant (and disclose that it modifies the author's seed-loop semantics).

### Cost / reproducibility guardrails

- RunPod is not automatically equivalent to Modal; reserve final Modal reproduction for a selected eligible paper.
- Store actual command, full stderr/stdout, seed, git SHA, device, model revision, data version, wall time and exact metric definition.
- Do not trust an apparent 100% baseline if classification margins are at 1e-15 numerical noise.
- Separate author-exact reproduction from robustness extensions, low-resource approximations and educational artifacts.
- Keep the one-paper/one-Space submission constraint and five-paper cap visible.
