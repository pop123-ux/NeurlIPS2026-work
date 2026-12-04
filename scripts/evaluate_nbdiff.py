#!/usr/bin/env python3
"""Score genuine NBDiff GSM8K generations against public final numeric answers."""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
import numpy as np
from research.registry import ROOT
from research.evidence import sha256

NUM=re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")

def last_number(text):
    text=str(text).split("####")[-1]
    matches=NUM.findall(text)
    if not matches:return None
    try:return float(matches[-1].replace(",",""))
    except ValueError:return None

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generations",type=Path,required=True)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    if not args.generations.is_file():p.error("Missing real generations JSONL")
    groups=defaultdict(list)
    for line in args.generations.read_text().splitlines():
        if not line.strip():continue
        row=json.loads(line)
        gold=last_number(row.get("reference"))
        pred=last_number(row.get("response"))
        if gold is None:continue
        correct=(pred is not None and abs(pred-gold)<=1e-6*max(1.0,abs(gold)))
        groups[(int(row["seed"]),int(row["block_length"]))].append({
            "id":row["id"],"predicted_value":pred,"reference":gold,
            "correct":bool(correct),"elapsed_s":row.get("elapsed_s")})
    if not groups:raise ValueError("No real reference labels could be evaluated")
    summaries=[]
    for (seed,block),rows in sorted(groups.items()):
        summaries.append({"seed":seed,"block_length":block,"n":len(rows),
                          "gsm8k_final_numeric_accuracy_pct":100*sum(r["correct"] for r in rows)/len(rows),
                          "mean_inference_seconds":float(np.mean([r["elapsed_s"] for r in rows if r["elapsed_s"] is not None])),
                          "source_sha256":sha256(args.generations),
                          "metric_scope":"GSM8K final numeric answer extraction; not a model's general ability"})
    target=args.out or args.generations.parent/"gsm8k_evaluation.json"
    target.write_text(json.dumps({"summaries":summaries,
                                 "reference_source":"GSM8K held-out labels"},indent=2)+"\n")
    print(target)

if __name__=="__main__":main()
