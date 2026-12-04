#!/usr/bin/env python3
"""Fast, resumable, REAL NeurIPS 2026 experiment scheduler.

Usage:
    python scripts/campaign.py preflight
    python scripts/campaign.py plan --profile pilot
    python scripts/campaign.py run --profile pilot --execute
    python scripts/campaign.py run --profile full --execute --only remasking,est
    python scripts/campaign.py report

Costly tasks are never executed without --execute. Missing inputs/dependencies
are marked BLOCKED (not succeeded). Completed measured archives are reused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from research.registry import ids
from research.evidence import sha256

STATE=ROOT/"runs"/"campaign"/"state.json"
ENVS=Path(os.environ.get("N2026_ENVS_DIR","/workspace/.venvs"))
PAPER_ENV={
    "est":"est",
    "est_sweep":"est",
    "est_baselines":"est",
    "remasking":"remasking",
    "nbdiff":"nbdiff",
    "est_import":"core",
    "ctc":"core",
    "arfp":"core",
    "disentangle":"disentangle",
    "disentangle_vae":"disentangle",
}
SOURCE_IDS={
    "est":"2505.23086",
    "est_sweep":"2505.23086",
    "est_baselines":"2505.23086",
    "est_import":"2505.23086",
    "remasking":"2606.12232",
    "nbdiff":"2512.06776",
    "ctc":"2601.22947",
    "arfp":"2605.01217",
    "disentangle":"2410.22559",
    "disentangle_vae":"2410.22559",
}

def now():
    return datetime.now(timezone.utc).isoformat()

@dataclass
class Job:
    name:str
    task:str
    profile:str
    command:list[str]
    required:list[str]
    output:str
    gpu:bool=False
    permission:str=""
    notes:str=""
    def id(self):
        blob=json.dumps({"name":self.name,"task":self.task,"command":self.command,
                         "profile":self.profile},sort_keys=True)
        return self.task+"-"+hashlib.sha256(blob.encode()).hexdigest()[:12]

def make_jobs(profile):
    if profile not in ("pilot","full"):raise ValueError(profile)
    full=profile=="full"
    runs=[]

    def add(task,name,flags,required,output,gpu=False,permission="",notes=""):
        env=PAPER_ENV[task]
        executable=str(ENVS/f"neurlips_{env}"/"bin"/"python")
        if not Path(executable).exists() and env=="core":
            executable=sys.executable  # core is always runnable from project root
        # Always use file-based entrypoints to avoid name/package confusion.
        scripts={
            "est_import":"scripts/import_previous_est.py",
            "est":"tasks/est.py",
            "est_sweep":"tasks/est_sweep.py",
            "est_baselines":"tasks/est_baselines.py",
            "remasking":"tasks/remasking.py",
            "nbdiff":"tasks/nbdiff.py",
            "ctc":"tasks/ctc.py",
            "arfp":"tasks/arfp.py",
            "disentangle":"tasks/disentangle.py",
            "disentangle_vae":"tasks/disentangle_vae.py",
        }
        cmd=[executable,str(ROOT/scripts[task]),*flags]
        runs.append(Job(name,task,profile,cmd,required,output,gpu,permission,notes))

    add("est_import","Reuse measured EST+TFN+MACE archives",[
        "--est-zip","inputs/EST_Author_5Seed_Results.zip",
        "--baseline-zip","inputs/EST_TFN_MACE_5Seed_Results.zip",
        "--output","outputs/est_evidence.csv"
    ],["inputs/EST_Author_5Seed_Results.zip","inputs/EST_TFN_MACE_5Seed_Results.zip"],
        "outputs/est_evidence.csv",notes="No GPU: imports already-completed measured experiments, never relabels as new runs")

    # Run author EST only when existing real evidence not available (avoids duplicate compute).
    if full:
        add("est","Exact author Table 5 verification",[
            "--archive","inputs/est_expressiveness.zip","--device","cuda",
            "--folds","3","10","100","--runs","5","--epochs","1500",
            "--with-tests","--run-id","campaign_est_reference","--execute"
        ],["inputs/est_expressiveness.zip"],
          "runs/campaign_est_reference/benchmark/run.json",gpu=True,
          notes="Exact author's two-example training task, NOT held-out accuracy")


        add("est_baselines","Original-source TFN/MACE matched controls",[
            "--archive","inputs/est_expressiveness.zip",
            "--folds","3","10","100",
            "--models","tfn","mace","--seeds","0","1","2","3","4",
            "--readouts","original","--epochs","1500",
            "--run-id","campaign_est_baselines","--execute"
        ],["inputs/est_expressiveness.zip"],
          "runs/campaign_est_baselines/summary.json",gpu=True,
          notes="Matched original TFN/MACE source; reuse prior measured ZIP if already imported")

        add("est_sweep","Author mechanism: grid/gain/phase controls",[
            "--archive","inputs/est_expressiveness.zip","--profile","full",
            "--run-id","campaign_est_mechanisms","--execute"
        ],["inputs/est_expressiveness.zip"],
          "runs/campaign_est_mechanisms/summary.json",gpu=True,
          notes="Extensions beyond Table 5, with fresh seeds and original source pinned")

    if full:
        seeds=["10","11","12","13","14"]
        methods=["fastdllm","wino","saber","cover"]
        blocks=["32","128"]
    else:
        seeds=["10"]
        methods=["fastdllm","wino"]
        blocks=["32","128"]
    remask=["--model","llada","--benchmark","gsm8k",
            "--methods",*methods,"--block-lengths",*blocks,"--seeds",*seeds,
            "--run-id",f"campaign_remasking_{profile}","--execute"]
    if not full:remask.extend(["--num-samples","16"])
    add("remasking","Original remasking Pareto evaluation",remask,[],
        f"runs/campaign_remasking_{profile}/protocol.json",gpu=True,
        notes="True upstream model and dataset; no mock scores; original benchmark reported limitations")

    nbdiff=["--prompts","inputs/nbdiff_prompts.jsonl",
            "--blocks",*(["16","32","64"] if full else ["16","32"]),
            "--seeds",*(["10","11","12","13","14"] if full else ["10"]),
            "--run-id",f"campaign_nbdiff_{profile}","--trust-remote-code","--execute"]
    add("nbdiff","Original NBDiff 7B real inference",nbdiff,["inputs/nbdiff_prompts.jsonl"],
        f"runs/campaign_nbdiff_{profile}/generations.jsonl",gpu=True,
        permission="N2026_TRUST_REMOTE_CODE",
        notes="Requires review of model remote code and a suitable GPU; inference != training reproduction")

    add("ctc","Paired CE/CTC model outputs",[
        "--predictions","inputs/paired_ctc_ce.jsonl","--bootstrap","2000",
        "--run-id",f"campaign_ctc_{profile}"
    ],["inputs/paired_ctc_ce.jsonl"],f"runs/campaign_ctc_{profile}/summary.json",
      notes="Evaluation of actual CE/CTC predictions, NOT a CTC trainer")

    threshold=os.environ.get("ARFP_THRESHOLD")
    encoder=os.environ.get("ARFP_ENCODER")
    add("arfp","Privacy/restoration measured pairs",[
        "--measurements","inputs/arfp_evaluation.jsonl","--threshold",threshold or "NaN",
        "--encoder-name",encoder or "UNREGISTERED","--run-id",f"campaign_arfp_{profile}"
    ],["inputs/arfp_evaluation.jsonl"],f"runs/campaign_arfp_{profile}/summary.json",
       permission="ARFP_THRESHOLD,ARFP_ENCODER",
       notes="Requires pre-registered frozen face encoder, thresholds and consented identities")

    add("disentangle_vae","Real dSprites diagonal vs full covariance beta-VAE",[ 
        "--dataset","inputs/dsprites.npz","--profile",profile,
        "--run-id",f"campaign_disentangle_vae_{profile}","--execute"
    ],["inputs/dsprites.npz"],f"runs/campaign_disentangle_vae_{profile}/summary.json",gpu=True,
      notes="Independent actual dSprites VAE implementation; MIG measured, paper AAS not computed")

    add("disentangle","Real decoder Jacobian controls",[
        "--decoder","inputs/decoder.pt","--latent-codes","inputs/latents.npy",
        "--run-id",f"campaign_disentangle_{profile}"
    ],["inputs/decoder.pt","inputs/latents.npy"],
      f"runs/campaign_disentangle_{profile}/jacobian_diagnostics.json",
      permission="N2026_TRUST_DECODER",
      notes="Exploratory; no theorem falsification without verified C1/C2 assumptions")

    return runs

def env_python(job):
    return Path(job.command[0])

def blockers(job):
    issues=[]
    for req in job.required:
        if not (ROOT/req).is_file():issues.append("missing input: "+req)
    if not env_python(job).is_file():
        issues.append("missing Python env: bash scripts/install_paper_env.sh "+PAPER_ENV[job.task])
    if job.permission:
        for key in job.permission.split(","):
            if not os.environ.get(key):
                issues.append("missing explicit permission/setting: "+key)
    if job.task=="arfp":
        try:
            val=float(os.environ.get("ARFP_THRESHOLD","nan"))
            if not -1.0 <= val <= 1.0:issues.append("ARFP_THRESHOLD must be finite cosine cutoff [-1,1]")
        except ValueError:issues.append("ARFP_THRESHOLD must be numeric")
        if os.environ.get("ARFP_ENCODER","").strip().upper()=="UNREGISTERED":
            issues.append("ARFP_ENCODER must name actual frozen encoder")
    if job.gpu and os.environ.get("N2026_SKIP_GPU_CHECK")!="1" and env_python(job).is_file():
        try:
            output=subprocess.run(
                [str(env_python(job)),"-c",
                 "import torch; assert torch.cuda.is_available(), 'CUDA not available'"],
                capture_output=True,text=True,timeout=25)
            if output.returncode:
                issues.append("CUDA unavailable in task environment: "+
                              (output.stderr.strip()[-300:] or "torch CUDA check failed"))
        except (OSError,subprocess.TimeoutExpired) as exc:
            issues.append("GPU task env diagnostic failed: "+str(exc))
    return issues

def load_state():
    if not STATE.exists():return {}
    return json.loads(STATE.read_text(encoding="utf-8"))

def save_state(obj):
    STATE.parent.mkdir(parents=True,exist_ok=True)
    temp=STATE.with_suffix(".tmp")
    temp.write_text(json.dumps(obj,indent=2,default=str)+"\n")
    temp.replace(STATE)

def collect(profile,only=None):
    jobs=make_jobs(profile)
    if only:jobs=[j for j in jobs if j.task in only]
    return jobs

def print_jobs(jobs,existing=None):
    existing=existing or {}
    for job in jobs:
        state=existing.get(job.id(),{})
        if state.get("status")=="completed" and (ROOT/job.output).is_file():
            status="COMPLETE"
            issues=[]
        else:
            issues=blockers(job)
            status="BLOCKED" if issues else "READY"
        print(f"[{status:<8}] {job.name:<49} {job.id()}",flush=True)
        if issues:print("  - "+"; ".join(issues),flush=True)
        if status=="READY":print("  $ "+" ".join(job.command),flush=True)
    print("Every report is evidence-dependent. No completed task implies a falsification.",flush=True)

def execute_job(job,state):
    jid=job.id()
    sub=ROOT/"runs"/"campaign"/"jobs"/jid
    sub.mkdir(parents=True,exist_ok=True)
    (sub/"command.json").write_text(json.dumps({"job":asdict(job)},indent=2)+"\n")
    started=now()
    state[jid]={"status":"running","name":job.name,"task":job.task,
                "started_utc":started,"command":job.command,"output":job.output}
    save_state(state)
    print("START",job.name,flush=True)
    code=-1;t0=time.monotonic()
    try:
        # Everything remains in foreground; stdout is streamed and logged.
        with (sub/"full.log").open("a") as logfile:
            with subprocess.Popen(job.command,cwd=ROOT,stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT,text=True,bufsize=1) as proc:
                for line in proc.stdout:
                    logfile.write(line);logfile.flush()
                    print(line,end="",flush=True)
                code=proc.wait()
        if code!=0:raise RuntimeError("Experiment exited with code "+str(code))
        if not (ROOT/job.output).is_file():
            raise RuntimeError("Task exited 0 but required measured output missing: "+job.output)
        result={"status":"completed","result_sha256":sha256(ROOT/job.output)}
    except Exception as exc:
        result={"status":"failed","error":str(exc)}
        print("FAILED:",job.name,str(exc),flush=True)
    result.update({"name":job.name,"task":job.task,"finished_utc":now(),
                   "started_utc":started,"elapsed_sec":time.monotonic()-t0,
                   "returncode":code,"command":job.command,"output":job.output})
    state[jid]=result
    (sub/"record.json").write_text(json.dumps(result,indent=2)+"\n")
    save_state(state)
    return result["status"]

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="action",required=True)
    subs.add_parser("status",help="Show persistent recorded job states and artifacts")
    subs.add_parser("preflight",help="Inspect input/env readiness without executing GPU work")
    for subcommand in ["plan","run"]:
        p=subs.add_parser(subcommand)
        p.add_argument("--profile",choices=["pilot","full"],default="pilot")
        p.add_argument("--only",default="",help="Comma-separated task IDs")
        if subcommand=="run":
            p.add_argument("--execute",action="store_true",help="Required for any experiment")
            p.add_argument("--retry-failed",action="store_true")
            p.add_argument("--budget-minutes",type=float,default=None)
            p.add_argument("--fail-fast",action="store_true")
    subs.add_parser("report",help="Generate explicit completed/failed/blocked markdown and JSON")
    a=parser.parse_args(argv)
    state=load_state()
    if a.action=="status":
        print("Persistent campaign state:",STATE)
        if not state:print("No jobs executed yet")
        for jid,r in state.items():
            exists=(ROOT/r.get("output","__no_output__")).exists()
            print(jid,r.get("task"),r.get("status"),"output_present="+str(exists))
        return
    if a.action=="preflight":
        print_jobs(collect("pilot")+collect("full"),state)
        return
    if a.action in ("plan","run"):
        only=set(filter(None,a.only.split(",")))
        invalid=only-set(PAPER_ENV)
        if invalid:parser.error("Unknown task ID(s): "+str(invalid))
        jobs=collect(a.profile,only)
        if a.action=="plan" or not a.execute:
            print_jobs(jobs,state)
            if a.action=="run":print("Dry-run. Add --execute to incur costs.")
            return
        started=time.monotonic()
        for job in jobs:
            jid=job.id();last=state.get(jid,{})
            if last.get("status")=="completed" and (ROOT/job.output).is_file():
                print("SKIP existing complete:",job.name)
                continue
            if last.get("status")=="failed" and not a.retry_failed:
                print("SKIP failed (use --retry-failed):",job.name)
                continue
            if job.task in ("est","est_baselines") and (ROOT/"outputs"/"est_evidence.csv").is_file():
                print("SKIP unnecessary EST retraining: previous measured evidence imported:",job.name)
                continue
            problems=blockers(job)
            if problems:
                state[jid]={"status":"blocked","task":job.task,"name":job.name,
                            "reason":problems,"checked_utc":now(),"output":job.output}
                save_state(state)
                print("BLOCKED:",job.name,"; ".join(problems),flush=True)
                continue
            if a.budget_minutes is not None and (time.monotonic()-started)/60>=a.budget_minutes:
                print("Soft time budget reached; stopping between jobs.")
                break
            result=execute_job(job,state)
            if result=="failed" and a.fail_fast:break
        return
    if a.action=="report":
        report=[]
        for job in collect("pilot")+collect("full"):
            r=state.get(job.id(),{})
            record={"job_id":job.id(),"profile":job.profile,"paper_id":SOURCE_IDS[job.task],
                    "task":job.task,"name":job.name,
                    "status":r.get("status","not_started"),
                    "output_present":(ROOT/job.output).is_file(),
                    "output":job.output,"reason":r.get("reason",[]),
                    "elapsed_sec":r.get("elapsed_sec"),"returncode":r.get("returncode")}
            report.append(record)
        dest=ROOT/"outputs"/"campaign"
        dest.mkdir(parents=True,exist_ok=True)
        (dest/"status.json").write_text(json.dumps(report,indent=2)+"\n")
        lines=["# Evidence campaign status","","**Not a scientific verdict.** Only actual run outputs are counted.","",
               "| Paper | Track | Stage | Status | Output |","| --- | --- | --- | --- | --- |"]
        for r in report:
            lines.append("| "+ " | ".join(map(str,[r["paper_id"],r["task"],r["profile"],
                        r["status"],r["output"]]))+" |")
        (dest/"status.md").write_text("\n".join(lines)+"\n")
        print("Report saved:",dest)
        for r in report:print(r["paper_id"],r["task"],r["profile"],r["status"])

if __name__=="__main__":main()
