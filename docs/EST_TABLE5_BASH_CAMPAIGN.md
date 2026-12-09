# Run EST Table 5 end to end with Bash + Modal

**Goal:** complete the registered NeurIPS 2026 Table 5 comparison on 3-fold/10-fold rotationally symmetric graphs. Use Junyi An's **exact private EST source** for the EST experiment; use a pinned, independently matched TFN/MACE implementation from the public Joshi et al. `geometric-gnn-dojo` code. These are **not claimed to be the authors' unreleased exact TFN/MACE training configurations**.

Junyi's email explicitly says his private `est_expressiveness.zip` contains EST theoretical experiments only. The original source SHA-256 from the previous Modal audit is `39a2d9deb1c7cc08a4c0cc6a804ea97585907bb65344d0d2e503b9c3df71c9e2`. Do not republish the ZIP without permission.

## 1. Start in the existing research repository

```bash
cd /workspace/NeurlIPS2026-work   # or your actual clone directory
git pull origin main
python -m pip install 'modal>=1,<2'
modal setup
bash -n scripts/est_table5_pipeline.sh
python -m unittest discover -s tests -p test_est_table5_pipeline.py -v
bash scripts/est_table5_pipeline.sh preflight
```

The `preflight` command checks that your Modal session can inspect the existing private source and original EST result Volumes. It does not consume GPU training credits. Make sure the private source volume `neurips-est-private-inputs` contains `/est_expressiveness.zip` before GPU execution.

If source is absent from the private volume, download the real attached ZIP *privately* from the author's earlier email and place it at `inputs/est_expressiveness.zip`. Then run `bash scripts/est_table5_pipeline.sh upload-source`. This checks the source hash before uploading it. **Do not commit the ZIP or place it in a public HF dataset.** The Gmail connector currently reports this ZIP as an unsupported attachment type, so this repository cannot automatically retrieve the bytes from the email.

## 2. Audit the EST runs that already executed on Modal

```bash
bash scripts/est_table5_pipeline.sh fetch-est
bash scripts/est_table5_pipeline.sh audit-est
```

This downloads the existing `neurips-est-repro-output:/est_modal_5seed_results.zip`, validates ZIP CRC, hashes, 15 measured records/checkpoints, parameter and source manifest, original benchmark and numerical-test exit codes/logs, and explicitly reports incomplete history evidence. The read-only audit does **not** make up missing logs, infer hidden training curves or prove checkpoint contents from filenames alone.

The audit checks 3/10/100 × five seeds; only 3 and 10 are the registered Table 5 comparison. n=100 is an extension.

The previous separate audit note reported success, but do not assume all claims are verified until this step operates on the **raw original archive**.

## 3. Run the TFN/MACE baselines on Modal

```bash
# Four low-cost pilot fits (3-fold/10-fold, TFN/MACE, seed 0)
bash scripts/est_table5_pipeline.sh pilot --execute

# Twenty full fits (3-fold/10-fold × TFN/MACE × five seeds, 1500 epochs each)
bash scripts/est_table5_pipeline.sh full --execute
```

The Modal launcher uses `gpu='L4'` and pulls the original author ZIP from an account-scoped private Volume. TFN/MACE implementations are sourced at the pinned public Joshi repository commit `e1c710ec8016cabe547f696bfc9cfdc259a46b91`, not re-implemented as placeholders. It trains against the exact two graphs generated from Junyi's private code, with `L=1`, FP64, Adam, 0.0003 learning rate, 1500 epochs, and seeds 0–4. The primary readout is the original baseline readout; the optional center-node readout is a **separate sensitivity test** requiring its own run ID.

All output logs, checkpoints, per-run metrics, initialization seeds, environment pins, and process exit codes stay in `neurips-est-controls-output`. Failed runs are preserved, not re-labeled successful.

## 4. Retrieve results and produce the report

```bash
bash scripts/est_table5_pipeline.sh fetch-baselines
bash scripts/est_table5_pipeline.sh report
```

The report creates an immutable timestamped folder in `outputs/`, with:

- `summary.json` — EST/baseline archive verification and status (verified, incomplete, or candidate discrepancy).
- `measurements.csv` — 3-/10-fold individual measured seeds for all three models.
- `table5_comparison.csv` — accuracy mean/SD, margins and substantial-separation checks.
- `REPORT.md` — reported versus measured comparison and scientific limitations.

You may also invoke the orchestrator with `bash scripts/est_table5_pipeline.sh all --execute`, **after** confirming the author archive and credentials. This deliberately runs paid GPU jobs and refuses to overwrite an existing complete result archive.

## 5. Original code reproducibility and remaining caveat

The original EST source is *private* and comes from the author. The public baseline TFN/MACE code is independently matched but not identical to the EST authors' unpublished run script. Treat a result consistent with the paper as **consistent under a matched independent protocol**, not as a byte-exact reproduction of the unseen baseline experiment.

The author supplied the code with usage instructions and extreme-case references, but did **not** provide exact TFN/MACE configurations. Recovering those exact configurations (or receiving them from the authors) is the outstanding condition for exact author-to-author Table 5 parity.

**No full Modal campaign was launched by authoring these scripts.** This project cannot access your Modal cloud account/Volumes in this chat. The script runs when invoked from your authenticated shell, and records the actual results rather than assuming success.

## Safeguards

- Existing EST evidence is **reused** rather than wastefully retrained.
- Source archives, checkpoints and logs remain private unless reviewed.
- No synthetic graphs/results are included in publication artifacts.
- The 50% baseline output is evaluated with margins and cross-entropy to avoid treating floating-point ties as a meaningful model success.
- A candidate discrepancy triggers protocol reinspection, not an automatic falsification verdict.

## Windows PowerShell (no Bash or WSL)

Use the native [PowerShell campaign runner](../scripts/est_table5_pipeline.ps1) from the root of your Windows clone:

```powershell
git pull origin main
python -m pip install "modal>=1,<2"
modal setup

.\scripts\est_table5_pipeline.ps1 -Mode preflight
.\scripts\est_table5_pipeline.ps1 -Mode fetch-est
.\scripts\est_table5_pipeline.ps1 -Mode audit-est
.\scripts\est_table5_pipeline.ps1 -Mode pilot -Execute
.\scripts\est_table5_pipeline.ps1 -Mode full -Execute
.\scripts\est_table5_pipeline.ps1 -Mode fetch-baselines
.\scripts\est_table5_pipeline.ps1 -Mode report
```

Or, after verifying the private inputs: `.\scripts\est_table5_pipeline.ps1 -Mode all -Execute`. The `-Execute` flag is required for GPU stages. The PowerShell script uses the same private Modal Volumes and Python evaluators as the Bash version. If Windows blocks local scripts, review your PowerShell execution policy and run in an authorized environment. The PowerShell wrapper has not been executed against your private Modal workspace from this chat.

### Python 3.14 Modal deprecation warnings on Windows PowerShell

If `py -m modal` prints a `WindowsSelectorEventLoopPolicy`
`DeprecationWarning`, that warning alone does not mean Modal failed.
Windows PowerShell 5.1 can turn harmless native stderr into
`NativeCommandError` when `$ErrorActionPreference='Stop'`. The PowerShell
runner now scopes `$ErrorActionPreference='Continue'` around native
`py -m modal` calls and explicitly checks nonzero exit codes afterward.

You can also suppress just this upstream warning for the current session:

```powershell
$env:PYTHONWARNINGS = 'ignore::DeprecationWarning:modal._utils.async_utils'
py -m modal --version
py -m modal volume ls neurips-est-private-inputs
git pull origin main
.\scripts\est_table5_pipeline.ps1 -Mode preflight
```

This does not create missing private Volumes or authenticate Modal;
those errors still return nonzero exit codes and stop the runner.
