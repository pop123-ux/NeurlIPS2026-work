#!/usr/bin/env python3
"""Source-pinned EST attention/grid/gain/phase ablation campaign.

Uses Junyi An's exact author ZIP, extracted into ignored private vendor/
directories. A surgical self-only attention control replaces ONLY
scaled_dot_product_attention(q,k,v) with the identity-on-values v; and a
separate seed-offset patch enables untouched initialization seeds 10-14.
Every modification is hashed, stored and explicitly labelled.

Full profile: 75 unique fresh fits (five seeds each for ablation, grid, gain,
plus a phase-paired seed across three symmetry orders). No held-out claim.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from research.registry import ROOT
from research.evidence import sha256, freeze

AUTHOR="est_rotsym_repro"
ORIGINAL_SNIPPET="for training_seed in range(args.runs):"
ATTENTION_SNIPPET="out = F.scaled_dot_product_attention(q, k, v)"
SEED_LINE='start_seed = int(os.environ.get("EST_SEED_START", "0"))'

def install_sources(archive):
    archive=Path(archive).resolve()
    if not archive.is_file():raise FileNotFoundError(archive)
    base=ROOT/"vendor"/"est_mechanism_sources"
    base.mkdir(parents=True,exist_ok=True)
    source=base/"original"/AUTHOR
    modified=base/"selfonly"/AUTHOR
    with zipfile.ZipFile(archive) as z:
        members=z.namelist()
        if AUTHOR+"/viz/benchmark_rotsym.py" not in members:
            raise ValueError("Not the author's Table 5 experiment archive")
        for entry in z.infolist():
            member=Path(entry.filename)
            if member.is_absolute() or ".." in member.parts:
                raise ValueError("Archive contains unsafe path")
        for kind in ("original","selfonly"):
            dest=base/kind
            for entry in z.infolist():
                if entry.filename.startswith(AUTHOR+"/") and not entry.is_dir():
                    destination=(dest/entry.filename)
                    destination.parent.mkdir(exist_ok=True,parents=True)
                    # Verify existing source instead of overwriting already-measured implementation.
                    if destination.exists():
                        continue
                    destination.write_bytes(z.read(entry))
    # Seed patch is deliberately minimal and affects ONLY the seed loop.
    for root in (source,modified):
        file=root/"viz"/"benchmark_rotsym.py"
        s=file.read_text()
        if ORIGINAL_SNIPPET in s:
            if s.count(ORIGINAL_SNIPPET)!=1 or s.count("args = parser.parse_args()")!=1:
                raise RuntimeError("Author benchmark changed: cannot safely apply seed-offset patch")
            s=s.replace(ORIGINAL_SNIPPET,"for training_seed in range(start_seed, start_seed + args.runs):")
            s=s.replace("args = parser.parse_args()",
                        "args = parser.parse_args()\n    "+SEED_LINE)
            file.write_text(s)
        if SEED_LINE not in file.read_text():
            raise RuntimeError("Missing seed-offset patch in "+str(file))
    # Self-only: every direction receives only its own V; no cross-grid communication.
    file=modified/"est"/"est_block.py"
    s=file.read_text()
    if ATTENTION_SNIPPET in s:
        if s.count(ATTENTION_SNIPPET)!=1:raise RuntimeError("Unexpected attention implementation")
        s=s.replace(ATTENTION_SNIPPET,"out = v  # SELF-ONLY: identity attention, no cross-direction mixing")
        file.write_text(s)
    if "out = v  # SELF-ONLY" not in file.read_text():
        raise RuntimeError("Failed to apply self-only attention control")
    return source,modified,{
        "private_author_archive_sha256":sha256(archive),
        "original_benchmark_seed_offset_sha256":sha256(source/"viz"/"benchmark_rotsym.py"),
        "original_est_block_sha256":sha256(source/"est"/"est_block.py"),
        "selfonly_est_block_sha256":sha256(modified/"est"/"est_block.py"),
        "selfonly_patch":ATTENTION_SNIPPET+" -> out = v",
        "seed_offset_patch":ORIGINAL_SNIPPET+" -> range(start_seed, start_seed + args.runs)",
    }

def phase_seeds(fold, n=5):
    """Choose distinct k values where possible, disclose phase collisions."""
    seen=set();picked=[];repeated=[]
    for seed in range(101,10101):
        k=random.Random(seed).randint(1,fold)
        item={"data_seed":seed,"k":k,"phase_radians":2*math.pi/(fold+k)}
        if k not in seen:
            picked.append(item);seen.add(k)
        else:
            repeated.append(item)
        if len(picked)>=min(n,fold):break
    if len(picked)<n:picked.extend(repeated[:n-len(picked)])
    if len(picked)<n:raise RuntimeError("Cannot create requested phases")
    return picked[:n]

def plan(profile):
    full=profile=="full"
    n=5 if full else 1
    jobs=[];seen=set()
    def add(fold,phase,op,grid,gain,seed_start,seed_count,tag,control="author"):
        key=(fold,phase,op,grid,gain,seed_start,seed_count,control)
        if key in seen:return
        seen.add(key)
        jobs.append({"fold":fold,"data_seed":phase,"operation":op,
                     "grid_samples":grid,"gain":gain,"seed_start":seed_start,
                     "seed_count":seed_count,"tag":tag,"control":control})
    for op in ("est","selfonly","pointwise","linear"):
        add(100,0,op,64,8192,10,n,"attention", "selfonly" if op=="selfonly" else "author")
    for samples in (16,32,64,128):
        add(100,0,"est",samples,8192,10,n,"grid")
    for gain in ((1,256,1024,4096,8192,16384) if full else (4096,8192)):
        add(100,0,"est",64,gain,10,n,"gain")
    for fold in (3,10,100):
        for i,p in enumerate(phase_seeds(fold,5 if full else 1)):
            add(fold,p["data_seed"],"est",64,8192,10+i,1,"phase")
    return jobs

def execute_one(job,roots,output,epochs,lr,device):
    name="n{fold}_data{data_seed}_{operation}_s{grid_samples}_g{gain}_seed{seed_start}".format(**job)
    dest=output/"jobs"/name
    if (dest/"done.json").is_file():return json.loads((dest/"done.json").read_text())
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError("Incomplete job directory requires manual review: "+str(dest))
    dest.mkdir(parents=True,exist_ok=True)
    root=roots[1] if job["control"]=="selfonly" else roots[0]
    op="est" if job["operation"]=="selfonly" else job["operation"]
    file=(dest/"raw_results.json").resolve()
    command=[sys.executable,"-m","viz.benchmark_rotsym",
             "--device",device,"--folds",str(job["fold"]),"--max-ell","1",
             "--data-seeds",str(job["data_seed"]),"--grid-samples",str(job["grid_samples"]),
             "--channels","32","--operations",op,"--gains",str(job["gain"]),
             "--dtype","float64","--runs",str(job["seed_count"]),
             "--epochs",str(epochs),"--lr",str(lr),"--rotation-count","4",
             "--output",str(file)]
    env=os.environ.copy()
    env["EST_SEED_START"]=str(job["seed_start"])
    env["OMP_NUM_THREADS"]="1"
    start=time.monotonic()
    with (dest/"run.log").open("w") as log:
        proc=subprocess.Popen(command,cwd=root,env=env,stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in proc.stdout:
            log.write(line);log.flush()
            print(line,end="",flush=True)
        code=proc.wait()
    status={"job":job,"source":str(root),"source_sha256":sha256(root/"viz"/"benchmark_rotsym.py"),
            "command":command,"exit_code":code,"elapsed_seconds":time.monotonic()-start,
            "result_file":str(file)}
    if code:
        (dest/"failed.json").write_text(json.dumps(status,indent=2)+"\n")
        raise RuntimeError("Author benchmark returned "+str(code)+"; log: "+str(dest/"run.log"))
    doc=json.loads(file.read_text())
    records=doc.get("records",[])
    if len(records)!=job["seed_count"]:
        raise RuntimeError("Incomplete author benchmark: "+str(len(records))+" expected "+str(job["seed_count"]))
    expected=set(range(job["seed_start"],job["seed_start"]+job["seed_count"]))
    if {r["seed"] for r in records}!=expected:
        raise AssertionError("Training seed offset failed: source experiment mutated unexpectedly")
    status["status"]="completed"
    status["actual_run_count"]=len(records)
    status["mean_training_accuracy_pct"]=sum(r["final"]["accuracy_pct"] for r in records)/len(records)
    status["minimum_margin"]=min(r["final"]["minimum_logit_margin"] for r in records)
    (dest/"done.json").write_text(json.dumps(status,indent=2)+"\n")
    return status

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",required=True)
    parser.add_argument("--profile",choices=["pilot","full"],default="pilot")
    parser.add_argument("--run-id",default="est_mechanism_ablations")
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--epochs",type=int,default=None)
    parser.add_argument("--lr",type=float,default=3e-4)
    parser.add_argument("--execute",action="store_true")
    args=parser.parse_args()
    jobs=plan(args.profile)
    epochs=args.epochs if args.epochs is not None else (1500 if args.profile=="full" else 2)
    print("Source-grounded EST jobs:",len(jobs),"independent fits:",sum(j["seed_count"] for j in jobs))
    print("Attention self-only is a code modification; phase tests are an extension, not official Table 5")
    if not args.execute:
        for j in jobs:print(j)
        return
    root,modified,source_info=install_sources(args.archive)
    dest=ROOT/"runs"/args.run_id
    dest.mkdir(exist_ok=True,parents=True)
    freeze(dest)
    (dest/"source_provenance.json").write_text(json.dumps(source_info,indent=2)+"\n")
    statuses=[]
    for j in jobs:
        try:
            statuses.append(execute_one(j,(root,modified),dest,epochs,args.lr,args.device))
        except Exception as e:
            statuses.append({"job":j,"status":"failed","error":str(e)})
    report={"profile":args.profile,"epochs":epochs,"lr":args.lr,"source":source_info,
            "planned_jobs":len(jobs),"planned_seed_fits":sum(x["seed_count"] for x in jobs),
            "completed_jobs":sum(x.get("status")=="completed" for x in statuses),
            "in_sample_only":True,"note":"Mechanism/phase tests are extensions; not official Table 5 falsification",
            "phase_seeds":{str(n):phase_seeds(n,5 if args.profile=="full" else 1) for n in (3,10,100)},
            "runs":statuses}
    (dest/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Completed:",report["completed_jobs"],"/",report["planned_jobs"])
    if report["completed_jobs"]!=len(jobs):
        raise SystemExit("Some experiments failed. See full logs and rerun incomplete IDs after inspection.")

if __name__=="__main__":main()
