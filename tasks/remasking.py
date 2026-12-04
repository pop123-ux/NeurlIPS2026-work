"""Five-seed matched evaluation using the actual remasking paper's src/eval.py.

Runs real LLaDA/Dream and public benchmarks. No fake generations; no implicit
claim that short-block behavior refutes the paper (which already reports it).
Generated code benchmarks execute code; use a sandbox with --allow-code-evaluation.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from research.registry import ROOT
from research.evidence import run, freeze, sha256

REPO="https://github.com/stipefrkovic/remasking-dllm.git"
METHODS=["fastdllm","wino","saber","cover"]
MODELS=["llada","dream"]
BENCHMARKS=["gsm8k","math500","humaneval","mbpp"]

def ensure_repo(path):
    if not path.exists():
        subprocess.run(["git","clone","--depth","1",REPO,str(path)],check=True)
    if not (path/"src"/"eval.py").is_file():raise RuntimeError("Missing official src/eval.py")
    return subprocess.check_output(["git","rev-parse","HEAD"],cwd=path,text=True).strip()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=MODELS,default="llada")
    p.add_argument("--benchmark",choices=BENCHMARKS,default="gsm8k")
    p.add_argument("--methods",nargs="+",choices=METHODS,default=["fastdllm","wino"])
    p.add_argument("--block-lengths",nargs="+",type=int,default=[32,128])
    p.add_argument("--seeds",nargs="+",type=int,default=[10,11,12,13,14])
    p.add_argument("--num-samples",type=int,default=None,help="Explicit reduced scale for smoke tests only")
    p.add_argument("--run-id",default="remasking_matched_5seed")
    p.add_argument("--execute",action="store_true")
    p.add_argument("--allow-code-evaluation",action="store_true",help="Only on sandboxed GPU environment")
    a=p.parse_args()
    if a.benchmark in ("humaneval","mbpp") and not a.allow_code_evaluation:
        p.error("Generated-code benchmarks require a sandbox and explicit permission")
    if min(a.block_lengths)<1 or len(a.seeds)!=len(set(a.seeds)):
        p.error("Invalid block length or repeated seed")
    if a.num_samples is not None and a.num_samples<1:p.error("num-samples must be positive")
    commands=[]
    for seed in a.seeds:
        for block in a.block_lengths:
            for method in a.methods:
                conf=f"configs/{a.model}/{a.benchmark}/{method}.yaml"
                cmd=[sys.executable,"src/eval.py","--config",conf,"--seed",str(seed),
                     "--set",f"generation_args.block_length={block}"]
                if a.num_samples is not None:cmd.append(f"num_samples={a.num_samples}")
                commands.append((seed,block,method,cmd))
    print("SOURCE:",REPO)
    for _,_,_,cmd in commands:print("COMMAND:"," ".join(cmd))
    print("TOTAL real upstream evaluations:",len(commands))
    if not a.execute:return
    vendor=ROOT/"vendor"/"remasking-dllm"
    sha=ensure_repo(vendor)
    out=ROOT/"runs"/a.run_id
    if out.exists():raise FileExistsError(f"Refusing overwrite: {out}")
    out.mkdir(parents=True)
    freeze(out)
    (out/"protocol.json").write_text(json.dumps({
        "source_repo":REPO,"source_git_commit":sha,
        "seed_flag_verified_from_official_src_eval":True,
        "model":a.model,"benchmark":a.benchmark,"methods":a.methods,
        "block_lengths":a.block_lengths,"seeds":a.seeds,
        "num_samples":a.num_samples,
        "warning":"Reduced num_samples changes scale. Compare fixed dataset, checkpoints and NFE budgets."
    },indent=2)+"\n")
    for seed,block,method,cmd in commands:
        sub=out/f"{a.model}_{a.benchmark}_{method}_block{block}_seed{seed}"
        base=vendor/"results"
        before={str(f.resolve()):sha256(f) for f in base.rglob("*") if f.is_file()} if base.exists() else {}
        run(cmd,sub,cwd=vendor)
        # Copy generated result files into the dedicated run directory.
        if base.exists():
            new=[]
            for f in base.rglob("*"):
                if not f.is_file():continue
                key=str(f.resolve());checksum=sha256(f)
                if before.get(key)!=checksum:
                    target=sub/"upstream_results"/f.relative_to(base)
                    target.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(f,target);new.append(str(target))
            (sub/"captured_files.json").write_text(json.dumps(new,indent=2)+"\n")
    print("Full per-seed logs, source revision and upstream outputs:",out)

if __name__=="__main__":main()
