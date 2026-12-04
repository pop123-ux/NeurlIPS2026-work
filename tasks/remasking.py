"""Run the paper's real Fast-dLLM/WINO/Saber/COVER evaluation scripts.

NOT an artificial sampler. Downloads real model weights and benchmark datasets.
Every condition uses the same model, benchmark and block size; logged NFEs should
be matched or plotted as a compute-accuracy Pareto frontier, not averaged blindly.
Use --execute to incur costs. For generated-code benchmarks use a sandbox.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from research.registry import ROOT
from research.evidence import run,freeze

REPO="https://github.com/stipefrkovic/remasking-dllm.git"
METHODS=["fastdllm","wino","saber","cover"]
MODELS=["llada","dream"]
BENCHMARKS=["gsm8k","math500","humaneval","mbpp"]

def ensure_repo(path):
    if not path.exists():
        subprocess.run(["git","clone","--depth","1",REPO,str(path)],check=True)
    if not (path/"src"/"eval.py").is_file():raise RuntimeError("Expected author src/eval.py")
    return subprocess.check_output(["git","rev-parse","HEAD"],cwd=path,text=True).strip()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=MODELS,default="llada")
    p.add_argument("--benchmark",choices=BENCHMARKS,default="gsm8k")
    p.add_argument("--methods",nargs="+",choices=METHODS,default=["fastdllm","wino"])
    p.add_argument("--block-lengths",nargs="+",type=int,default=[32,128])
    p.add_argument("--seed",type=int,default=10)
    p.add_argument("--run-id",default="remasking_matched")
    p.add_argument("--execute",action="store_true")
    p.add_argument("--allow-code-evaluation",action="store_true",help="Only on sandboxed GPU environment")
    a=p.parse_args()
    if a.benchmark in ("humaneval","mbpp") and not a.allow_code_evaluation:
        p.error("Code benchmarks execute untrusted generations. Sandbox them and pass --allow-code-evaluation.")
    if any(x<1 for x in a.block_lengths):p.error("Block lengths must be positive")
    commands=[]
    for block in a.block_lengths:
        for method in a.methods:
            conf=f"configs/{a.model}/{a.benchmark}/{method}.yaml"
            commands.append([sys.executable,"src/eval.py","--config",conf,
                             "--set",f"generation_args.block_length={block}"])
    print("SOURCE:",REPO)
    for x in commands:print("COMMAND:"," ".join(x))
    if not a.execute:return
    vendor=ROOT/"vendor"/"remasking-dllm"
    sha=ensure_repo(vendor)
    out=ROOT/"runs"/a.run_id
    if out.exists():raise FileExistsError(f"Refusing to overwrite {out}")
    out.mkdir(parents=True)
    freeze(out)
    (out/"protocol.json").write_text(json.dumps({
        "source_repo":REPO,"source_git_commit":sha,"seed_flag_status":"Author eval CLI controls seeding in configs; inspected seed from outputs required",
        "model":a.model,"benchmark":a.benchmark,"methods":a.methods,
        "blocks":a.block_lengths,"requested_seed":a.seed,
        "note":"Do not claim 5-seed significance until config/internal seeds are verified"
    },indent=2)+"\n")
    for block in a.block_lengths:
        for method in a.methods:
            cmd=[sys.executable,"src/eval.py","--config",f"configs/{a.model}/{a.benchmark}/{method}.yaml",
                 "--set",f"generation_args.block_length={block}"]
            run(cmd,out/f"{a.model}_{a.benchmark}_{method}_block{block}",cwd=vendor)
    print("Preserve upstream outputs in vendor/remasking-dllm/results/ and upload full logs")

if __name__=="__main__":main()
