"""Capture actual commands, exit codes, dependencies, and complete raw logs."""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from .registry import ROOT

def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()

def run(command,run_dir,cwd=ROOT):
    run_dir=Path(run_dir);run_dir.mkdir(parents=True,exist_ok=True)
    if (run_dir/"run.json").exists():raise FileExistsError(f"Won't overwrite {run_dir}")
    start=datetime.now(timezone.utc).isoformat();t0=time.monotonic()
    with (run_dir/"full.log").open("w") as log:
        proc=subprocess.Popen(command,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in proc.stdout:
            print(line,end="",flush=True);log.write(line);log.flush()
        code=proc.wait()
    meta={"command":command,"start_utc":start,"elapsed_s":time.monotonic()-t0,
          "returncode":code,"status":"completed" if code==0 else "FAILED",
          "python":sys.version,"platform":platform.platform(),"cwd":str(cwd)}
    try:
        import torch
        meta.update(torch=torch.__version__,cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except ImportError:pass
    (run_dir/"run.json").write_text(json.dumps(meta,indent=2,default=str)+"\n")
    if code:raise RuntimeError(f"Failed with code {code}; see {run_dir}/full.log")
    return meta

def freeze(dest):
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    with (dest/"pip_freeze.txt").open("w") as out:
        subprocess.run([sys.executable,"-m","pip","freeze"],stdout=out,check=True)
    return dest/"pip_freeze.txt"

def archive_run(folder,output):
    """Package one experiment, including nested per-condition logs.

    A source-grounded result may have a root run.json (single command), a
    protocol.json (multi-run suite), or a measured summary at root. A
    suite can also have run.json only inside child directories.
    """
    folder=Path(folder).resolve();output=Path(output).resolve()
    if not folder.is_dir():
        raise ValueError(f"Run directory does not exist: {folder}")
    manifest_names={"run.json","protocol.json","summary.json","jacobian_diagnostics.json"}
    has_manifest=any((folder/name).is_file() for name in manifest_names)
    has_nested=any(folder.rglob("run.json"))
    if not (has_manifest or has_nested):
        raise ValueError("No experiment manifest; refusing to archive unverified files")
    all_files=sorted(p for p in folder.rglob("*") if p.is_file() and p.resolve()!=output)
    if not all_files:
        raise ValueError("Run directory is empty")
    output.parent.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(output,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for path in all_files:
            z.write(path,path.relative_to(folder))
    return output
