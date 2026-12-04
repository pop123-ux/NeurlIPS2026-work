#!/usr/bin/env python3
"""Stage and explicitly publish a GENUINE Codex/agent trace to a HF DATASET.

The hackathon asks for trace on a Hub dataset, not only in a Space.
Do not invent or summarize fake traces; only accept existing real JSONL events.
No network call without publish --confirm-public.
"""
import argparse
import json
import re
import shutil
from pathlib import Path
from research.registry import ROOT,load,select
from research.evidence import sha256
SENSITIVE=[re.compile(r"hf_[A-Za-z0-9]{20,}"),re.compile(r"ghp_[A-Za-z0-9]{20,}"),
           re.compile(r"sk-[A-Za-z0-9]{20,}"),
           re.compile(r"-----BEGIN (?:OPENSSH |RSA )?PRIVATE KEY-----"),
           re.compile(r"(?i)(?:api[_-]?key|hf_token|access[_-]?token)\s*[:=]\s*['\"][^'\"]{10,}")]
def target(pid):return ROOT/"outputs"/"traces"/pid

def verify_text(content):
    lines=content.splitlines()
    if not lines:raise ValueError("Empty trace")
    events=[json.loads(line) for line in lines if line.strip()]
    if not events:raise ValueError("No JSONL agent events")
    if any(p.search(content) for p in SENSITIVE):
        raise ValueError("Possible credential in agent trace; sanitize before staging")
    if any("est_expressiveness.zip" in json.dumps(x) for x in events):
        print("WARNING: Private author artifact filename appears. Review for personal data.")
    return len(events)

def stage(args):
    select([args.paper_id])
    if not args.trace.is_file():raise FileNotFoundError(args.trace)
    raw=args.trace.read_text(encoding="utf-8")
    n=verify_text(raw)
    dest=args.destination or target(args.paper_id)
    if dest.exists():raise FileExistsError(dest)
    dest.mkdir(parents=True)
    (dest/"trace.jsonl").write_text(raw)
    meta={"paper_id":args.paper_id,"actual_recorded_events":n,
          "source_sha256":sha256(args.trace),"trace_sha256":sha256(dest/"trace.jsonl"),
          "agent":args.agent,"scientific_scope":"original agent session events, not synthesized",
          "published":False,"manual_review_required":True}
    (dest/"provenance.json").write_text(json.dumps(meta,indent=2)+"\n")
    (dest/"README.md").write_text(
        "---\nlanguage:\n- en\nlicense: cc-by-4.0\n---\n\n"
        "# NeurIPS 2026 Reproduction Agent Trace\n\n"
        "Paper: https://arxiv.org/abs/"+args.paper_id+"\n\n"
        "This dataset stores the genuine recorded "+args.agent+
        " session events. Remove secrets, personal data and confidential author"
        " attachments before publishing. See provenance.json.\n")
    print("Staged genuine trace dataset:",dest,"events:",n)
    print("IMPORTANT: manually review sensitive text and model outputs before public upload.")

def publish(args):
    select([args.paper_id])
    if not args.confirm_public:raise SystemExit("--confirm-public required")
    if not args.repo_id or "/" not in args.repo_id:
        raise SystemExit("--repo-id YOUR_HF_USERNAME/YOUR_TRACE_DATASET required")
    dest=args.destination or target(args.paper_id)
    if not (dest/"trace.jsonl").is_file():raise FileNotFoundError("Stage original trace first")
    n=verify_text((dest/"trace.jsonl").read_text())
    from huggingface_hub import HfApi
    api=HfApi()
    print("HF account:",api.whoami().get("name"))
    api.create_repo(args.repo_id,repo_type="dataset",exist_ok=True,private=False)
    api.upload_folder(folder_path=str(dest),repo_id=args.repo_id,repo_type="dataset",
        commit_message="Publish reviewed NeurIPS 2026 agent trace")
    print("PUBLIC trace dataset: https://huggingface.co/datasets/"+args.repo_id)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest="action",required=True)
    for name in ("stage","publish"):
        q=subs.add_parser(name)
        q.add_argument("--paper-id",required=True)
        q.add_argument("--destination",type=Path)
        if name=="stage":
            q.add_argument("--trace",type=Path,required=True)
            q.add_argument("--agent",default="Codex CLI")
        if name=="publish":
            q.add_argument("--repo-id",required=True)
            q.add_argument("--confirm-public",action="store_true")
    args=p.parse_args()
    {"stage":stage,"publish":publish}[args.action](args)

if __name__=="__main__":main()
