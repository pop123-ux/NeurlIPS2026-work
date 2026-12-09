# Run the independent ARFP reconstruction on Modal

**This runs an independently implemented PyTorch approximation, not the authors' unreleased TensorFlow code or the registered LFW Table 3 comparison.** A completed GPU run is not evidence that the paper's claim has been verified or falsified.

Source: [tasks/modal_arfp.py](../tasks/modal_arfp.py). The source is mounted into the Modal container; the dataset and encoder are **not included in the Docker image**.

## 1. Authenticate and prepare private Modal volumes

Run from the root of `NeurlIPS2026-work`:

```bash
python -m pip install 'modal>=1,<2'
modal setup
modal volume create --version=2 neurips-arfp-private-inputs
modal volume create --version=2 neurips-arfp-private-runs
```

If a volume already exists, do not recreate or overwrite it.

The **private input** directory on the machine issuing the upload must have:
- `inputs/consented_lfw_train.npz` — licensed/consented image array, exclusively key `x` shaped `[N,3,112,112]`, float32 values in `[-1,1]`, no names or identities. This file is NOT provided by the project.
- `inputs/frozen_encoder.pt` — trusted, pretrained and validated TorchScript face-recognition encoder with the expected preprocessing. This file is NOT provided.
- `inputs/DATA_LICENSE.txt` — a genuine written record of permission for your specific dataset and cloud processing. **Do not create a dummy document to satisfy a code check.**

Only after obtaining legitimate inputs:

```bash
modal volume put neurips-arfp-private-inputs inputs/consented_lfw_train.npz /consented_lfw_train.npz
modal volume put neurips-arfp-private-inputs inputs/frozen_encoder.pt /frozen_encoder.pt
modal volume put neurips-arfp-private-inputs inputs/DATA_LICENSE.txt /DATA_LICENSE.txt
```

**Important:** this uploads biometric image data to your account-scoped cloud storage; make sure your consent/license covers third-party cloud processing, access controls and storage region. This is not a public HF bucket or repository.

## 2. First run: zero GPU training

```bash
modal run tasks/modal_arfp.py
```

The default calls a **CPU-only remote preflight** to check input existence, non-empty permission record, and absence of an existing result ID. It does NOT validate the legal sufficiency of the permission or the scientific adequacy of the face encoder. It does not initialize the PyTorch trainer or request a GPU.

## 3. Execute one short training pilot

```bash
modal run tasks/modal_arfp.py --execute --ablation full --seed 0 --epochs 1 --batch-size 16 --max-batches 10
```

To compare with the no-ARAT ablation under matched compute and initialization seed:

```bash
modal run tasks/modal_arfp.py --execute --ablation no_arat --seed 0 --epochs 1 --batch-size 16 --max-batches 10
```

Both are **10-batch software/optimization pilots**, not a defensible 5-seed paper reproduction. Keep outputs private. The trainer validates the actual array and encoder only during execution.

## 4. Retrieve your private artifacts

```bash
modal volume ls neurips-arfp-private-runs
mkdir -p outputs/arfp_modal
modal volume get neurips-arfp-private-runs /arfp_full_seed0 outputs/arfp_modal/arfp_full_seed0
modal volume get neurips-arfp-private-runs /arfp_no_arat_seed0 outputs/arfp_modal/arfp_no_arat_seed0
```

Each run records a checkpoint, per-step losses, source/input hashes in the trainer manifest, runner log, and Modal metadata. Failures are preserved under the run ID; do not silently overwrite them. **Do not upload these files to a public repo** without a privacy and licensing audit.

## 5. Scientific work still missing

To address the registered **Table 3 (LFW)** claim, the study still needs the actual ARFP author checkpoints/code (or a validated reconstruction with an explicit parity qualification); matching Chameleon/Fawkes baselines and DiffPure/CycleGAN/BINN restorers; the same LFW split, frozen face recognizer, metric definitions, attack budgets, and independent trials. Use the paired scorer [tasks/arfp_table3.py](../tasks/arfp_table3.py) only on measured predictions. See [docs/ARFP_REPRODUCTION_V2.md](ARFP_REPRODUCTION_V2.md).

Original face photos, biometric embeddings, labels, nonce/key material, and identifiable training logs must not enter the public submission.
