#!/usr/bin/env python3
"""Stage submission materials with actual logs, environment and claim evidence.

Produces a LOCAL, unpublished review bundle for one eligible paper.
Requires ACTUAL measured CSV, not synthetic figures. Direct publishing remains
a deliberate, separate human-reviewed action.
"""
import argparse
import json
import shutil
from pathlib import Path
import pandas as pd
from research.registry import ROOT,load
from research.evidence import sha256

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-id",required=True)
    parser.add_argument("--evidence-csv",type=Path,default=ROOT/"outputs"/"all_evidence.csv")
    parser.add_argument("--run-dir",type=Path,action="append",default=[])
    parser.add_argument("--verdict-file",type=Path,required=True)
    parser.add_argument("--agent-trace-file",type=Path,required=True)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    papers={p["arxiv_id"]:p for p in load()["papers"]}
    if args.paper_id not in papers:parser.error("Paper not in six-candidate shortlist")
    if not args.evidence_csv.is_file():parser.error("No measured evidence CSV")
    df=pd.read_csv(args.evidence_csv)
    cols={"paper_id","model","seed","metric","value","protocol","source"}
    if not cols.issubset(df):parser.error("Wrong measurement schema")
    df=df[df.paper_id.astype(str)==args.paper_id]
    if df.empty:parser.error("No measured results for this paper")
    if not args.verdict_file.is_file() or not args.agent_trace_file.is_file():
        parser.error("Provide genuine scientific verdict and agent trace")
    dest=args.output or ROOT/"outputs"/"submissions"/args.paper_id
    if dest.exists():raise FileExistsError("Refusing to overwrite previous staged review: "+str(dest))
    dest.mkdir(parents=True)
    df.to_csv(dest/"measured_results.csv",index=False)
    shutil.copy(args.verdict_file,dest/"verdict.md")
    shutil.copy(args.agent_trace_file,dest/"agent_trace.jsonl")
    logs=dest/"logs";logs.mkdir()
    manifest=[]
    for i,runfolder in enumerate(args.run_dir):
        if not runfolder.is_dir():raise FileNotFoundError(runfolder)
        sources=[]
        for path in runfolder.rglob("*"):
            if not path.is_file():continue
            if path.name in ("full.log","run.log","record.json","run.json","protocol.json",
                             "source_provenance.json","pip_freeze.txt","metrics.json","summary.json"):
                # Public-facing material is an opt-in review staging area.
                target=logs/f"run_{i}"/path.relative_to(runfolder)
                target.parent.mkdir(parents=True,exist_ok=True)
                if path.stat().st_size>25_000_000:continue
                shutil.copy2(path,target)
                sources.append({"source":str(path),"sha256":sha256(path),"staged":str(target.relative_to(dest))})
        manifest.append({"original_directory":str(runfolder),"reviewable_files":sources})
    claim=ROOT/"data"/"official_claims"/(args.paper_id+".json")
    if claim.is_file():
        shutil.copy(claim,dest/"official_claim.json")
        text=json.loads(claim.read_text())
        claim_string=str(text.get("claim") or text.get("falsification_criterion") or "See original claim record")
    else:
        claim_string="Official claim has NOT been locally verified. Run n2026 claims before submission."
    report=["# Paper-reported vs. measured audit", "", "Paper: https://arxiv.org/abs/"+args.paper_id,"",
        "## Official claim (verbatim from cached dataset where available)",
        "",claim_string,"",
        "## Measured empirical evidence (do not mix protocols)", "",
        "| Model | Metric | N seeds | Observed mean | Minimum | Maximum |",
        "| --- | --- | ---: | ---: | ---: | ---: |"]
    for (model,metric,protocol),sub in df.groupby(["model","metric","protocol"]):
        report.append(f"| {model} | {metric} | {sub.seed.nunique()} | "
          f"{sub.value.mean():.5g} | {sub.value.min():.5g} | {sub.value.max():.5g} |")
    report+=["","## Mandatory human review",
      "Confirm the paper's EXACT numeric reference, claim alignment, seed independence, "
      "uncertainty, and failure cases. An arbitrary summary mean is not a falsification.",
      "","Check copied logs and agent trace for personal information and secrets before publishing.",
      "","## Source code",
      "The working reproduction code is the repository's tasks/, research/, and scripts/; "
      "any confidential author code is omitted until public redistribution is permitted."]
    (dest/"paper_vs_measured.md").write_text("\n".join(report)+"\n")
    (dest/"submission_manifest.json").write_text(json.dumps({
        "paper_id":args.paper_id,"measured_rows":len(df),
        "measured_sha256":sha256(dest/"measured_results.csv"),
        "verdict_sha256":sha256(dest/"verdict.md"),
        "agent_trace_sha256":sha256(dest/"agent_trace.jsonl"),
        "claim_verified":claim.is_file(),
        "run_source_manifest":manifest,
        "publicly_published":False,"human_redaction_required":True,
        "requires_modal_run_for_best_reproduction":True
    },indent=2)+"\n")
    print("Review bundle staged:",dest)
    print("Private by default; NOT published. Inspect all logs/trace and exact claims.")

if __name__=="__main__":main()
