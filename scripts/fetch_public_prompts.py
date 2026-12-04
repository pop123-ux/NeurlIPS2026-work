#!/usr/bin/env python3
"""Create REAL fixed public benchmark prompts from Hugging Face GSM8K.

No generated questions, labels or synthetic answers. NBDiff evaluation uses
public held-out GSM8K and reports its own predicted final-answer extraction.
"""
import argparse
import json
from pathlib import Path
from research.registry import ROOT
from research.evidence import sha256

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"inputs"/"nbdiff_prompts.jsonl")
    p.add_argument("--limit",type=int,default=32)
    p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--replace",action="store_true")
    args=p.parse_args()
    if args.out.exists() and not args.replace:
        print("Already have real prompt set:",args.out)
        return
    from datasets import load_dataset
    data=load_dataset("openai/gsm8k","main",split="test")
    if args.limit>len(data):p.error("Requested more prompts than held-out benchmark")
    shuffled=data.shuffle(seed=args.seed)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("w") as f:
        for i,row in enumerate(shuffled.select(range(args.limit))):
            answer=str(row["answer"]).split("####")[-1].strip()
            prompt=str(row["question"])+"\nPlease show your reasoning and give a final numerical answer."
            f.write(json.dumps({"id":f"gsm8k_test_{i}","prompt":prompt,
                "reference":answer,"source":"openai/gsm8k main test"},ensure_ascii=False)+"\n")
    meta={"dataset":"openai/gsm8k","config":"main","split":"test",
          "dataset_fingerprint":getattr(data,"_fingerprint",None),
          "shuffle_seed":args.seed,"n":args.limit,"local_sha256":sha256(args.out),
          "note":"Genuine GSM8K held-out prompts, not synthetic data"}
    args.out.with_suffix(".source.json").write_text(json.dumps(meta,indent=2)+"\n")
    print("Saved",args.limit,"real benchmark prompts:",args.out)

if __name__=="__main__":main()
