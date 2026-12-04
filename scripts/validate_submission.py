"""Pre-publication checklist. Never uploads automatically, never claims eligibility."""
import argparse
import json
import re
from pathlib import Path
from research.registry import load,select

REQUIRED=["app.py","README.md","requirements.txt","evidence.csv","verdict.md","agent_trace.jsonl"]
SECRET_PATTERNS=[r"hf_[A-Za-z0-9]{20,}",r"ghp_[A-Za-z0-9]{20,}",
                 r"sk-[A-Za-z0-9]{20,}",r"-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----"]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--space-dir",type=Path,required=True)
    p.add_argument("--paper-id",required=True)
    a=p.parse_args()
    select([a.paper_id])
    missing=[name for name in REQUIRED if not (a.space_dir/name).is_file()]
    flagged=[]
    for f in a.space_dir.rglob("*"):
        if not f.is_file() or f.stat().st_size>4_000_000:continue
        if f.suffix not in (".py",".json",".jsonl",".md",".txt",".csv",".toml",".yaml"):continue
        try:text=f.read_text(errors="ignore")
        except Exception:continue
        for pattern in SECRET_PATTERNS:
            if re.search(pattern,text):flagged.append(str(f))
    report={"paper_id":a.paper_id,"missing":missing,"possible_secrets":sorted(set(flagged)),
            "structural_checks_only":True,
            "human_review_required":["claim eligibility","personal-data scrub","license","source correctness","logs","falsification threshold","agent trace"],
            "ready_for_human_review":not missing and not flagged,
            "automatically_published":False}
    print(json.dumps(report,indent=2))
    if missing or flagged:raise SystemExit(2)

if __name__=="__main__":main()
