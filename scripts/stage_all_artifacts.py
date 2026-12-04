#!/usr/bin/env python3
"""Stage all data-supported Spaces and benchmark dataset cards (NO publish)."""
import argparse
import subprocess
import sys
from pathlib import Path
import pandas as pd
from research.registry import ROOT,load

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence-csv",type=Path,default=ROOT/"outputs"/"all_evidence.csv")
    args=p.parse_args()
    if not args.evidence_csv.is_file():
        raise SystemExit("No actual evidence CSV; run python scripts/compile_evidence.py first")
    df=pd.read_csv(args.evidence_csv)
    ready=sorted(set(df.paper_id.astype(str)))
    for paper in load()["papers"]:
        pid=paper["arxiv_id"]
        if pid not in ready:
            print("SKIP paper with no actual measured evidence:",pid)
            continue
        space=ROOT/"outputs"/"spaces"/pid
        dataset=ROOT/"outputs"/"datasets"/pid
        if not space.exists():
            subprocess.run([sys.executable,"scripts/artifact_pipeline.py","prepare",
                            "--paper-id",pid,"--evidence-csv",str(args.evidence_csv)],
                           cwd=ROOT,check=True)
        if not dataset.exists():
            subprocess.run([sys.executable,"scripts/create_dataset_card.py",
                            "--paper-id",pid,"--evidence-csv",str(args.evidence_csv)],
                           cwd=ROOT,check=True)
        print("STAGED (not published):",pid)
    print("Review all staged artifacts. Human verdict and real agent trace still required.")

if __name__=="__main__":main()
