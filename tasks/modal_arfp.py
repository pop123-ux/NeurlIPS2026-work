#!/usr/bin/env python3
"""Modal L4 runner for an independent (NOT author-exact) ARFP reconstruction.

Run from repository root. Preflight is CPU-only; training requires --execute.
Biometric inputs and model outputs stay in account-scoped Modal volumes.
No face images, embeddings, or trained checkpoints are uploaded to GitHub/HF.
"""
from __future__ import annotations
import json
import modal

app = modal.App("neurips-arfp-independent")

# Inputs are placed manually; never bake them into Docker images.
private_inputs = modal.Volume.from_name("neurips-arfp-private-inputs", create_if_missing=True)
private_runs = modal.Volume.from_name("neurips-arfp-private-runs", create_if_missing=True)
input_mount = private_inputs.with_mount_options(read_only=True)

inputs = {
    "train": "/mnt/private/consented_lfw_train.npz",
    "encoder": "/mnt/private/frozen_encoder.pt",
    "license": "/mnt/private/DATA_LICENSE.txt",
}
base_image = modal.Image.debian_slim(python_version="3.11")
train_image = (
    base_image
    .pip_install("torch==2.4.0", "numpy==1.26.4")
    .workdir("/root/work")
    .add_local_file("tasks/arfp_reference.py", "/root/work/arfp_reference.py")
    .add_local_file("tasks/arfp_train_independent.py", "/root/work/arfp_train_independent.py")
)

def make_run_id(ablation: str, seed: int) -> str:
    if ablation not in ("full", "no_arat"):
        raise ValueError("ablation must be full or no_arat")
    if seed < 0 or seed > 1_000_000:
        raise ValueError("seed outside allowed range")
    return f"arfp_{ablation}_seed{seed}"

@app.function(
    image=base_image, volumes={"/mnt/private": input_mount, "/mnt/results": private_runs},
    timeout=120
)
def preflight(ablation: str, seed: int):
    from pathlib import Path
    run_id = make_run_id(ablation, seed)
    missing = [k for k, p in inputs.items() if not Path(p).is_file()]
    license_ok = (
        "license" not in missing and
        bool(Path(inputs["license"]).read_text(encoding="utf-8").strip())
    )
    existing = Path("/mnt/results", run_id).exists()
    return {
        "stage": "preflight_only_no_gpu",
        "run_id": run_id,
        "files_present": {k: k not in missing for k in inputs},
        "license_record_nonempty": license_ok,
        "output_already_exists": existing,
        "ready_to_launch": not missing and license_ok and not existing,
        "scope": "independent PyTorch approximation, NOT authors' checkpoint or Table 3 reproduction"
    }

@app.function(
    image=train_image, gpu="L4", cpu=4, memory=16384, timeout=3600,
    volumes={"/mnt/private": input_mount, "/mnt/results": private_runs},
    max_containers=1,
)
def train(ablation: str, seed: int, epochs: int, batch_size: int, max_batches: int):
    import datetime
    import hashlib
    import os
    from pathlib import Path
    import shutil
    import subprocess
    import sys

    run_id = make_run_id(ablation, seed)
    if min(epochs, batch_size, max_batches) < 1:
        raise ValueError("epochs, batch_size and max_batches must be positive")
    destination = Path("/mnt/results") / run_id
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite previous run: {run_id}")
    for path in inputs.values():
        if not Path(path).is_file():
            raise FileNotFoundError("Required private input missing; run preflight")
    if not Path(inputs["license"]).read_text(encoding="utf-8").strip():
        raise ValueError("Permission record is blank")
    scratch = Path("/tmp/arfp-output")
    if scratch.exists():
        raise FileExistsError("Scratch directory unexpectedly exists")
    command = [
        sys.executable, "/root/work/arfp_train_independent.py",
        "--train-npz", inputs["train"],
        "--encoder-torchscript", inputs["encoder"],
        "--license-record", inputs["license"],
        "--output", str(scratch),
        "--ablation", ablation, "--seed", str(seed),
        "--device", "cuda", "--epochs", str(epochs),
        "--batch-size", str(batch_size),
        "--max-batches", str(max_batches),
        "--execute"
    ]
    completed = subprocess.run(
        command, cwd="/root/work", text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False
    )
    destination.mkdir(parents=True, exist_ok=False)
    if scratch.exists():
        for item in scratch.iterdir():
            if item.is_file():
                shutil.copy2(item, destination / item.name)
    # Logs remain private; do not dump model data or personal paths to stdout.
    (destination / "runner.log").write_text(completed.stdout, encoding="utf-8")
    sha = {
        item.name: hashlib.sha256(item.read_bytes()).hexdigest()
        for item in destination.iterdir() if item.is_file()
    }
    meta = {
        "run_id": run_id,
        "platform": "Modal",
        "gpu_requested": "L4",
        "scope": "independent reconstruction, not original ARFP or Table 3",
        "command": ["python", "arfp_train_independent.py", "--private-inputs-redacted",
                    "--ablation", ablation, "--seed", str(seed),
                    "--epochs", str(epochs), "--batch-size", str(batch_size),
                    "--max-batches", str(max_batches), "--execute"],
        "exit_code": completed.returncode,
        "completed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "sha256": sha,
        "private_volume": "neurips-arfp-private-runs",
    }
    (destination / "modal_run_metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    private_runs.commit()
    if completed.returncode != 0:
        raise RuntimeError(f"Trainer failed (exit {completed.returncode}); see private {run_id}/runner.log")
    return {
        "status": "completed_independent_training_pilot",
        "run_id": run_id,
        "saved_under_private_volume": "neurips-arfp-private-runs",
        "steps_recorded": json.loads((destination / "manifest.json").read_text())["steps"],
        "note": "NOT a paper reproduction or falsification; held-out Table 3 evaluation still needed",
    }

@app.local_entrypoint()
def main(
    execute: bool = False,
    ablation: str = "full",
    seed: int = 0,
    epochs: int = 1,
    batch_size: int = 16,
    max_batches: int = 10
):
    """No --execute means CPU preflight only; --execute starts paid GPU training."""
    result = preflight.remote(ablation, seed)
    print(json.dumps(result, indent=2))
    if not execute:
        print("GPU TRAINING NOT STARTED: pass --execute after reviewing the checks.")
        return
    if not result["ready_to_launch"]:
        raise RuntimeError("Preflight failed. Upload data/encoder/license or select an unused run ID.")
    print(json.dumps(train.remote(ablation, seed, epochs, batch_size, max_batches), indent=2))
