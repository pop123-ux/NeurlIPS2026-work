"""GPU runner for the official remasking-dLLM reproduction (arXiv:2606.12232).

Usage from Windows:
  py -m modal run tasks/modal_remasking.py --phase pilot --model-revision <40hex>
  py -m modal run tasks/modal_remasking.py --phase pilot --model-revision <40hex> --execute
  py -m modal run tasks/modal_remasking.py --phase five-seed --samples 64 --model-revision <40hex> --limit-conditions 4 --execute

The local entrypoint is NO GPU by default. --execute authorizes billed Modal
CPU snapshot preparation + an L4/A100 GPU function. Results persist on a Volume.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_SHA = "6a646da4a1c1a8b4fe93289dc075ebcd3e6dd160"
DATASET_SHA = "740312add88f781978c0658806c59bc2815b9866"
HF_MODEL = "GSAI-ML/LLaDA-8B-Instruct"
GPU = os.environ.get("REMASK_GPU", "A100-80GB")

# Use author's exact recorded dependency constraints rather than silently
# substituting a new PyTorch/Transformers stack.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .run_commands(
        "git clone https://github.com/stipefrkovic/remasking-dllm.git /opt/remasking-dllm",
        f"cd /opt/remasking-dllm && git checkout --detach {UPSTREAM_SHA}",
        "python -m pip install -r /opt/remasking-dllm/requirements.txt",
    )
    .add_local_file(str(ROOT / "scripts/remasking_repro.py"),
                    "/root/repro/scripts/remasking_repro.py", copy=True)
)

app = modal.App("neurips-2026-remasking-repro")
cache = modal.Volume.from_name("neurips-remasking-hf-cache", create_if_missing=True)
evidence = modal.Volume.from_name("neurips-remasking-evidence", create_if_missing=True)


@app.function(image=image, cpu=4, memory=8192, timeout=3600, volumes={"/cache": cache})
def cache_snapshots(model_revision: str, dataset_revision: str):
    """Downloads immutable revision snapshots before allocating expensive GPU."""
    import re
    from huggingface_hub import snapshot_download
    if not re.fullmatch(r"[a-f0-9]{40}", model_revision):
        raise ValueError("Provide the original immutable model SHA, not 'main'")
    if not re.fullmatch(r"[a-f0-9]{40}", dataset_revision):
        raise ValueError("Provide a fixed dataset SHA")
    os.environ["HF_HOME"] = "/cache/hf"
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    try:
        model = snapshot_download(HF_MODEL, revision=model_revision, cache_dir="/cache/hf",
                                  max_workers=4)
        dataset = snapshot_download("openai/gsm8k", revision=dataset_revision,
                                    repo_type="dataset", cache_dir="/cache/hf",
                                    allow_patterns=["README.md", "main/*"], max_workers=2)
        print("PINNED MODEL", model)
        print("PINNED DATASET", dataset)
        return model_revision, dataset_revision
    finally:
        cache.commit()


@app.function(image=image, gpu=GPU, cpu=4, timeout=21600,
              volumes={"/cache": cache, "/artifacts": evidence})
def execute_batch(phase: str, samples: int, limit_conditions: int,
                  model_revision: str, dataset_revision: str, model: str):
    """One GPU and strictly sequential evaluations; commits progress on exit."""
    from huggingface_hub import snapshot_download
    if samples < 1 or samples > 1319 or limit_conditions < 1 or limit_conditions > 8:
        raise ValueError("Safety limit: 1..1319 samples, 1..8 new conditions per billed job")
    if phase not in ("pilot", "five-seed") or model not in ("llada",):
        raise ValueError("Modal campaign currently implements only LLaDA GSM8K")
    os.environ["HF_HOME"] = "/cache/hf"
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    model_path = snapshot_download(HF_MODEL, revision=model_revision, cache_dir="/cache/hf",
                                   local_files_only=True)
    dataset_path = snapshot_download("openai/gsm8k", repo_type="dataset",
                                     revision=dataset_revision, cache_dir="/cache/hf",
                                     local_files_only=True)
    dest = f"/artifacts/{model}_{phase}_n{samples}"
    cmd = [
        sys.executable, "-u", "/root/repro/scripts/remasking_repro.py", "run",
        "--phase", phase, "--model", model, "--methods", "fastdllm", "wino",
        "--samples", str(samples), "--vendor", "/opt/remasking-dllm",
        "--model-revision", model_revision, "--dataset-revision", dataset_revision,
        "--source-commit", UPSTREAM_SHA,
        "--model-snapshot", model_path, "--dataset-snapshot", dataset_path,
        "--out", dest, "--limit-conditions", str(limit_conditions), "--execute",
    ]
    try:
        subprocess.run(cmd, check=True, cwd="/root/repro")
        print("EVIDENCE STORED:", dest)
        return dest
    finally:
        # Preserve successful partial cells and failure logs even if a later cell errs.
        evidence.commit()


@app.local_entrypoint()
def main(phase: str = "pilot", samples: int = 8, model_revision: str = "",
         dataset_revision: str = DATASET_SHA, model: str = "llada",
         limit_conditions: int = 4, execute: bool = False):
    if phase not in ("pilot", "five-seed") or samples < 1 or samples > 1319:
        raise ValueError("Invalid phase/samples")
    if limit_conditions < 1 or limit_conditions > 8:
        raise ValueError("Choose 1..8 new conditions per paid invocation")
    if not model_revision or len(model_revision) != 40:
        print("Provide --model-revision <40-character immutable revision> from the previous restored protocol.")
        print("To inspect upstream if no earlier pin exists: python -c \"from huggingface_hub import model_info; print(model_info('GSAI-ML/LLaDA-8B-Instruct').sha)\"")
        return
    total = 4 if phase == "pilot" else 60
    print(f"PLAN: {phase}, model={model}, questions/condition={samples}, "
          f"total conditions={total}, maximum NEW conditions this invocation={limit_conditions}, "
          f"GPU={GPU}, source={UPSTREAM_SHA}, model_sha={model_revision}.")
    if not execute:
        print("DRY RUN ONLY: no Modal function called, no billed GPU.")
        return
    if model != "llada":
        raise ValueError("Only LLaDA is currently wired into the Modal GPU launcher")
    print("Downloading pinned snapshots via billed CPU function before GPU allocation.")
    cache_snapshots.remote(model_revision, dataset_revision)
    print("Launching billed GPU job. Results persisted under Modal Volume neurips-remasking-evidence.")
    execute_batch.remote(phase, samples, limit_conditions, model_revision, dataset_revision, model)
