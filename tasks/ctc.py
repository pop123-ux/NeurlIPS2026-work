"""Matched CE-vs-CTC evaluation on ACTUAL saved model predictions.

Required input JSONL: {"case_id":str, "method":"CE"|"CTC",
"prediction":str, "reference":str, "seed":int, "split":str}
Computes paired exact match, edit similarity and bootstrap CI. This does NOT
train a CTC model; evaluated predictions must come from real independently
trained models, with identical data / decoding / budgets.
"""
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path
import numpy as np
from research.registry import ROOT

def norm(s):return re.sub(r"\s+"," ",s.strip()).lower()
def levenshtein(a,b):
    if len(a)>len(b):a,b=b,a
    prev=list(range(len(a)+1))
    for j,c in enumerate(b,1):
        curr=[j]
        for i,d in enumerate(a,1):
            curr.append(min(curr[-1]+1,prev[i]+1,prev[i-1]+(c!=d)))
        prev=curr
    return prev[-1]
def scores(pred,gold):
    p,g=norm(pred),norm(gold)
    return (float(p==g),1-levenshtein(p,g)/max(1,len(p),len(g)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions",type=Path,required=True)
    p.add_argument("--bootstrap",type=int,default=1000)
    p.add_argument("--run-id",default="ctc_matched")
    a=p.parse_args()
    if not a.predictions.is_file():p.error("Missing real model predictions")
    by_key=defaultdict(dict)
    for line in a.predictions.read_text().splitlines():
        if not line.strip():continue
        row=json.loads(line)
        if row.get("method") not in {"CE","CTC"}:raise ValueError("method must be CE or CTC")
        key=(row["case_id"],row["seed"],row["split"])
        if row["method"] in by_key[key]:raise ValueError(f"Duplicate measurement: {key}")
        by_key[key][row["method"]]=row
    aligned=[]
    for k,d in by_key.items():
        if set(d)=={"CE","CTC"}:
            if d["CE"]["reference"]!=d["CTC"]["reference"]:raise ValueError("Reference mismatch")
            ce=scores(d["CE"]["prediction"],d["CE"]["reference"])
            ctc=scores(d["CTC"]["prediction"],d["CTC"]["reference"])
            aligned.append({"case_id":k[0],"seed":k[1],"split":k[2],
                            "ce_em":ce[0],"ctc_em":ctc[0],"ce_edit":ce[1],"ctc_edit":ctc[1]})
    if not aligned:raise ValueError("No paired CE/CTC predictions found")
    diffs=np.array([v["ctc_em"]-v["ce_em"] for v in aligned])
    rng=np.random.default_rng(2026)
    boots=[float(rng.choice(diffs,len(diffs),replace=True).mean()) for _ in range(a.bootstrap)]
    out=ROOT/"runs"/a.run_id
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    (out/"pairs.json").write_text(json.dumps(aligned,indent=2)+"\n")
    result={"paired_samples":len(aligned),"ctc_minus_ce_exact_match":float(diffs.mean()),
            "bootstrap_95_ci":list(map(float,np.percentile(boots,[2.5,97.5]))),
            "seed_count":len({k["seed"] for k in aligned}),
            "status":"measured_prediction_comparison_not_full_training_reproduction",
            "input":str(a.predictions),"input_sha256":__import__("research.evidence",fromlist=["sha256"]).sha256(a.predictions)}
    (out/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))

if __name__=="__main__":main()
