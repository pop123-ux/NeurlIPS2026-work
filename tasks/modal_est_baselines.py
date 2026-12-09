"""Modal launcher for matched TFN/MACE controls against EST Table 5.

Place this file at tasks/modal_est_baselines.py in pop123-ux/NeurlIPS2026-work.
Uses tasks/est_baselines.py without changing its scientific implementation.

Run smoke test:
    modal run tasks/modal_est_baselines.py --pilot
Then five-seed matched comparison:
    modal run tasks/modal_est_baselines.py

Prerequisite: the private author ZIP is ALREADY in Modal Volume
`neurips-est-private-inputs` at `/est_expressiveness.zip`.

Important: baseline architectures come from pinned geometric-gnn-dojo;
these are matched implementations, NOT a reconstruction of unreleased
TFN/MACE configuration from the EST paper. All outcomes are in-sample.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import modal

app = modal.App("neurips-est-tfn-mace-controls")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch==2.4.0",
        "torch-geometric==2.6.1",
        "e3nn==0.5.7",
        "numpy==1.26.4",
        "scipy==1.16.1",
        "sympy==1.13.1",
        "opt-einsum==3.4.0",
        "opt-einsum-fx==0.1.4",
        "scikit-learn==1.7.1",
        "tqdm==4.66.4",
        "networkx==3.4.2",
        "ase==3.26.0",
    )
    .workdir("/root/work")
    .add_local_dir("research", "/root/work/research")
    .add_local_dir("tasks", "/root/work/tasks")
    .add_local_dir("catalog", "/root/work/catalog")
)

inputs = modal.Volume.from_name("neurips-est-private-inputs", create_if_missing=True)
outputs = modal.Volume.from_name("neurips-est-controls-output", create_if_missing=True)


@app.function(
    image=image,
    gpu="L4",
    timeout=10800,
    volumes={"/mnt/private": inputs, "/mnt/outputs": outputs},
)
def execute_baselines(pilot: bool = True) -> dict:
    import torch

    archive = Path("/mnt/private/est_expressiveness.zip")
    if not archive.is_file():
        raise FileNotFoundError(
            "Private author archive absent. Upload it to Modal Volume "
            "neurips-est-private-inputs at /est_expressiveness.zip first."
        )

    expected_sha256 = "39a2d9deb1c7cc08a4c0cc6a804ea97585907bb65344d0d2e503b9c3df71c9e2"
    digest = hashlib.sha256()
    with archive.open("rb") as inp:
        for chunk in iter(lambda: inp.read(1 << 20), b""):
            digest.update(chunk)
    observed_sha256 = digest.hexdigest()
    if observed_sha256 != expected_sha256:
        raise ValueError(f"Private source ZIP hash mismatch: {observed_sha256}; expected {expected_sha256}")

    run_id = "est_modal_controls_smoke" if pilot else "est_modal_controls_5seed"
    run_dir = Path("/root/work/runs") / run_id
    log_dir = Path("/mnt/outputs") / run_id
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "modal_driver.log"
    archive_file = Path("/mnt/outputs") / f"{run_id}.zip"
    if archive_file.exists():
        raise FileExistsError(f"Refusing to overwrite previous result: {archive_file}")

    command = [
        sys.executable,
        "tasks/est_baselines.py",
        "--archive", str(archive),
        "--folds", "3", "10",
        "--models", "tfn", "mace",
        "--seeds", *(["0"] if pilot else ["0", "1", "2", "3", "4"]),
        "--readouts", "original",
        "--data-seed", "0",
        "--epochs", "50" if pilot else "1500",
        "--lr", "0.0003",
        "--device", "cuda",
        "--run-id", run_id,
        "--execute",
    ]
    metadata = {
        "mode": "PILOT SMOKE TEST - NOT PAPER REPRODUCTION" if pilot else "FIVE-SEED MATCHED BASELINES",
        "paper_id": "2505.23086",
        "claim_scope": "TFN/MACE vs EST, L=1, n=3/10; TWO training examples; no held-out test",
        "scientific_limitation": "Matched models from a pinned independent public implementation, not authors' unreleased exact TFN/MACE config",
        "platform": "Modal",
        "private_author_archive_sha256": observed_sha256,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CUDA not available",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "command": command,
        "utc_started": datetime.now(timezone.utc).isoformat(),
    }
    (log_dir / "launch_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")

    env = os.environ.copy()
    env["PYTHONPATH"] = "/root/work"
    env["OMP_NUM_THREADS"] = "1"
    exit_code = None
    try:
        with log_file.open("w", encoding="utf-8") as out:
            proc = subprocess.Popen(
                command,
                cwd="/root/work",
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="", flush=True)
                out.write(line)
                out.flush()
            exit_code = proc.wait()
    finally:
        metadata["exit_code"] = exit_code
        metadata["utc_finished"] = datetime.now(timezone.utc).isoformat()
        (log_dir / "launch_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
        with zipfile.ZipFile(archive_file, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for root in (run_dir, log_dir):
                if root.is_dir():
                    for p in sorted(root.rglob("*")):
                        if p.is_file():
                            z.write(p, arcname=f"{root.name}/{p.relative_to(root)}")
        outputs.commit()

    if exit_code != 0:
        raise RuntimeError(f"Baseline process failed with exit {exit_code}; output saved to {archive_file}")

    return {
        "study": metadata["mode"],
        "exit_code": exit_code,
        "result_volume": "neurips-est-controls-output",
        "result_zip": archive_file.name,
        "fit_count": 4 if pilot else 20,
        "note": "Results are NOT yet validated, published or submitted. Inspect margins/CE and logs before claiming anything.",
    }


@app.local_entrypoint()
def main(pilot: bool = False):
    print(json.dumps(execute_baselines.remote(pilot=pilot), indent=2))