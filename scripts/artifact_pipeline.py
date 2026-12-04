#!/usr/bin/env python3
"""Stage, verify and optionally publish evidence-backed Hugging Face artifacts.

Nothing is uploaded unless the user runs publish with --confirm-public.
Requires measured CSV, manually reviewed verdict, and genuine agent trace
for a submission-ready Space. Source author ZIP and secrets are never copied.
"""
from __future__ import annotations
import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
import pandas as pd
from research.registry import ROOT,load,select
from research.evidence import sha256

PAPERS={p["arxiv_id"]:p for p in load()["papers"]}
NEEDED=["app.py","README.md","requirements.txt","evidence.csv",
        "verdict.md","agent_trace.jsonl","evidence_manifest.json"]
PUBLIC_SENSITIVE=[
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"-----BEGIN (?:OPENSSH |RSA )?PRIVATE KEY-----"),
    re.compile(r"(?i)(?:api[_-]?key|hf_token|access[_-]?token)\s*[:=]\s*['\"][^'\"]{10,}"),
]
FORBIDDEN_SUFFIX={".pt",".pth",".bin",".safetensors",".zip",".tar",".tar.gz"}
PUBLIC_TEXT_SUFFIX={".py",".csv",".json",".jsonl",".yaml",".yml",".md",".txt",".toml"}

def space_dir(pid):
    return ROOT/"outputs"/"spaces"/pid

def validate_evidence(path,pid):
    df=pd.read_csv(path)
    required={"paper_id","model","seed","metric","value","protocol","source"}
    if not required.issubset(df.columns):
        raise ValueError(f"Evidence CSV missing {sorted(required-set(df.columns))}")
    df=df[df.paper_id.astype(str)==pid].copy()
    if df.empty:raise ValueError("No measured evidence for this paper; Space not created")
    df["value"]=pd.to_numeric(df.value,errors="raise")
    if not df.value.map(lambda x: __import__("math").isfinite(x)).all():
        raise ValueError("Nonfinite evidence values")
    return df

def prepare(args):
    pid=args.paper_id
    select([pid])
    source=args.evidence_csv
    if not source.is_file():raise FileNotFoundError(source)
    df=validate_evidence(source,pid)
    dest=args.destination or space_dir(pid)
    if dest.exists():raise FileExistsError(f"Destination exists; review or choose another: {dest}")
    dest.mkdir(parents=True)
    shutil.copy(ROOT/"spaces"/"evidence_explorer"/"app.py",dest/"app.py")
    shutil.copy(ROOT/"spaces"/"evidence_explorer"/"requirements.txt",dest/"requirements.txt")
    df.to_csv(dest/"evidence.csv",index=False)
    paper=PAPERS[pid]
    disclaimer=("EST Table 5 uses the same two training graphs for training/evaluation; no held-out test."
                if pid=="2505.23086" else
                "The visualized metrics may be partial evaluations rather than full paper reproduction.")
    hf_header="---\ntitle: NeurIPS Evidence Explorer\nemoji: 🔬\ncolorFrom: blue\ncolorTo: purple\nsdk: gradio\napp_file: app.py\npinned: false\n---\n"
    body=("# "+paper["title"]+"\n\n"
          "Paper: https://arxiv.org/abs/"+pid+"\n\n"
          "**Data origin:** measured, user-supplied run outputs; independently review sources and protocols.\n\n"
          "**Scope warning:** "+disclaimer+"\n\n"
          "See evidence.csv for per-seed metrics, provenance, source identifiers and protocol. "
          "See verdict.md for reviewed scientific findings and agent_trace.jsonl for the actual recorded agent session. "
          "Experiments may be inconclusive; this Space does not assert falsification.\n")
    (dest/"README.md").write_text(hf_header+"\n"+body)
    metadata={"paper_id":pid,"paper_title":paper["title"],"paper_url":f"https://arxiv.org/abs/{pid}",
              "measured_rows":len(df),"evidence_source_sha256":sha256(source),
              "evidence_staged_sha256":sha256(dest/"evidence.csv"),
              "metrics":sorted(set(df.metric.astype(str))),"models":sorted(set(df.model.astype(str))),
              "status":"staged_not_published_or_scientifically_approved",
              "scope":disclaimer}
    (dest/"evidence_manifest.json").write_text(json.dumps(metadata,indent=2)+"\n")
    if args.verdict_file:
        if not args.verdict_file.is_file():raise FileNotFoundError(args.verdict_file)
        shutil.copy(args.verdict_file,dest/"verdict.md")
    else:
        (dest/"verdict_TEMPLATE.md").write_text(
            "# Scientific verdict — INCONCLUSIVE until reviewed\n\n"
            "## Claim and source\nPaste the exact official falsification criterion and paper claim.\n\n"
            "## Measured versus published\nUse only verified measurements and five-seed statistics.\n\n"
            "## Negative controls and numerical checks\nDescribe parity, true holdout and possible numerical artifacts.\n\n"
            "## Limitations\nScope, known author claims, run environment and unresolved confounders.\n")
    if args.agent_trace_file:
        if not args.agent_trace_file.is_file():raise FileNotFoundError(args.agent_trace_file)
        shutil.copy(args.agent_trace_file,dest/"agent_trace.jsonl")
    # Include OUR research CLI and protocols, NOT Junyi's privately provided ZIP.
    code=dest/"reproduction_code"
    code.mkdir()
    slug=paper["experiment"]
    src=ROOT/"tasks"/(slug+".py")
    if src.is_file():shutil.copy(src,code/src.name)
    (code/"README.md").write_text(
        "Source scripts from the owner-maintained NeurIPS2026-work repository; "
        "exact author code may require separate license-compliant download. "
        "Check each original commit, environment and experiment settings.\n")
    print("Staged:",dest,"rows",len(df))
    print("Not publishable until verdict.md and a real agent_trace.jsonl are added and verified.")
    return dest

def verify(args):
    pid=args.paper_id
    select([pid])
    path=args.destination or space_dir(pid)
    if not path.is_dir():raise FileNotFoundError(path)
    missing=[f for f in NEEDED if not (path/f).is_file()]
    flagged=[]
    for f in sorted(path.rglob("*")):
        if not f.is_file():continue
        rel=str(f.relative_to(path))
        if f.suffix in FORBIDDEN_SUFFIX or ".env" in f.name or "est_expressiveness" in f.name:
            flagged.append((rel,"forbidden/private artifact type"))
            continue
        if f.stat().st_size>8_000_000:
            flagged.append((rel,"text file too large; review before sharing"))
            continue
        if f.suffix not in PUBLIC_TEXT_SUFFIX:continue
        contents=f.read_text(encoding="utf-8",errors="replace")
        for pattern in PUBLIC_SENSITIVE:
            if pattern.search(contents):
                flagged.append((rel,"possible credential in public text"))
                break
    if (path/"agent_trace.jsonl").is_file():
        try:
            events=[json.loads(line) for line in (path/"agent_trace.jsonl").read_text().splitlines() if line.strip()]
            if len(events)<1:flagged.append(("agent_trace.jsonl","trace is empty"))
        except (json.JSONDecodeError,UnicodeDecodeError):
            flagged.append(("agent_trace.jsonl","invalid JSONL agent trace"))
    if (path/"verdict.md").is_file():
        verdict=(path/"verdict.md").read_text()
        if len(verdict.strip())<150:
            flagged.append(("verdict.md","verdict insufficiently detailed"))
        if not any(w in verdict.upper() for w in ("INCONCLUSIVE","REPRODUCED","NOT REPRODUCED","FALSIFIED")):
            flagged.append(("verdict.md","must explicitly state evidence-supported verdict"))
    if (path/"evidence.csv").is_file():
        try:validate_evidence(path/"evidence.csv",pid)
        except Exception as e:flagged.append(("evidence.csv",str(e)))
    report={"paper_id":pid,"directory":str(path),"missing":missing,
            "flags":flagged,"structural_pass":not missing and not flagged,
            "scientific_review_still_required":True,
            "publication_performed":False}
    (path/"publication_check.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
    if missing or flagged:raise SystemExit(2)
    return path

def publish(args):
    if not args.confirm_public:
        raise SystemExit("Refusing to publish without --confirm-public")
    if not args.repo_id:
        raise SystemExit("--repo-id USERNAME/SPACE_NAME required")
    pid=args.paper_id
    if "/" not in args.repo_id:raise ValueError("Use Hugging Face repository namespace/name")
    path=verify(args)
    from huggingface_hub import HfApi
    api=HfApi()
    user=api.whoami()
    print("Authenticated account:",user.get("name","unknown"))
    print("Creating/updating PUBLIC Hugging Face Space:",args.repo_id)
    api.create_repo(repo_id=args.repo_id,repo_type="space",space_sdk="gradio",
                    private=False,exist_ok=True)
    api.upload_folder(folder_path=str(path),repo_id=args.repo_id,repo_type="space",
                      commit_message="Publish reviewed NeurIPS paper reproduction evidence")
    print("Published Space: https://huggingface.co/spaces/"+args.repo_id)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="action",required=True)
    for name in ("prepare","verify","publish"):
        p=subs.add_parser(name)
        p.add_argument("--paper-id",required=True,choices=sorted(PAPERS))
        p.add_argument("--destination",type=Path)
        if name=="prepare":
            p.add_argument("--evidence-csv",type=Path,required=True)
            p.add_argument("--verdict-file",type=Path)
            p.add_argument("--agent-trace-file",type=Path)
        if name=="publish":
            p.add_argument("--repo-id",required=True)
            p.add_argument("--confirm-public",action="store_true")
    args=parser.parse_args()
    {"prepare":prepare,"verify":verify,"publish":publish}[args.action](args)

if __name__=="__main__":main()
