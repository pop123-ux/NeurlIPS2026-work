"""Evaluate the RELEASED NBDiff-7B checkpoint with the AUTHORS' generation_utils.

A real inference probe on fixed real prompts, NOT a reproduction of 7B training.
Requires --trust-remote-code after reviewing the upstream repository/model code.
Outputs raw text, generation latency and token counts for block-size comparisons.
"""
import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from research.registry import ROOT
from research.evidence import freeze

REPO="https://github.com/YuchuanTian/NBDiff.git"

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompts",type=Path,required=True,help="JSONL with id, prompt, reference(optional)")
    p.add_argument("--blocks",nargs="+",type=int,default=[16,32,64])
    p.add_argument("--seeds",nargs="+",type=int,default=[10,11,12,13,14])
    p.add_argument("--model-id",default="yuchuantian/NBDiff-7B-Instruct")
    p.add_argument("--max-new-tokens",type=int,default=128)
    p.add_argument("--run-id",default="nbdiff_blocks")
    p.add_argument("--trust-remote-code",action="store_true")
    p.add_argument("--execute",action="store_true")
    a=p.parse_args()
    if not a.prompts.is_file():p.error("Real prompts JSONL not found")
    prompts=[json.loads(line) for line in a.prompts.read_text().splitlines() if line.strip()]
    if not prompts:raise ValueError("No prompts provided")
    if len({x.get("id") for x in prompts})!=len(prompts):
        raise ValueError("Prompt IDs must be unique")
    if any(not isinstance(x.get("prompt"),str) for x in prompts):
        raise ValueError("Each prompt needs a real prompt string")
    print("Will evaluate",len(prompts),"prompts x",len(a.blocks),"block sizes x",len(a.seeds),"seeds")
    if not a.execute:return
    if not a.trust_remote_code:
        p.error("Upstream model requires trust_remote_code=True; review code then pass --trust-remote-code")
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    import importlib.util
    path=ROOT/"vendor"/"NBDiff"
    if not path.exists():subprocess.run(["git","clone","--depth","1",REPO,str(path)],check=True)
    source=path/"generation_utils.py"
    if not source.exists():raise RuntimeError("Missing official generation_utils.py")
    spec=importlib.util.spec_from_file_location("nbdiff_author_generation",source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    tokenizer=AutoTokenizer.from_pretrained(a.model_id,use_fast=False,trust_remote_code=True)
    model=AutoModelForCausalLM.from_pretrained(a.model_id,trust_remote_code=True,
                                               torch_dtype=torch.float16,device_map="auto").eval()
    out=ROOT/"runs"/a.run_id
    if out.exists():raise FileExistsError(f"Output directory exists: {out}")
    out.mkdir(parents=True)
    freeze(out)
    (out/"protocol.json").write_text(json.dumps({
        "model":a.model_id,"authors_generation_source":REPO,
        "note":"inference evaluation, NOT original 7B conversion/training reproduction",
        "blocks":a.blocks,"seeds":a.seeds,
        "max_new_tokens":a.max_new_tokens
    },indent=2)+"\n")
    with (out/"generations.jsonl").open("w") as f:
        for seed in a.seeds:
            random.seed(seed);torch.manual_seed(seed)
            if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
            for block in a.blocks:
                for item in prompts:
                    text=tokenizer.apply_chat_template(
                        [{"role":"user","content":item["prompt"]}],
                        tokenize=False,add_generation_prompt=True,continue_final_message=False)
                    inputs=tokenizer([text],return_tensors="pt",padding=True).to(model.device)
                    if torch.cuda.is_available():torch.cuda.synchronize()
                    t0=time.perf_counter()
                    with torch.inference_mode():
                        tokens=module.diffusion_generate(model,inputs.input_ids,
                            top_p=0.8,block_length=block,attention_mask=inputs.attention_mask,
                            temperature=1.0,max_new_tokens=a.max_new_tokens,alg="entropy",
                            mask_token_id=45830,eos_token_id=tokenizer.eos_token_id,num_small_blocks=8)
                    if torch.cuda.is_available():torch.cuda.synchronize()
                    duration=time.perf_counter()-t0
                    gen=tokens[:,inputs.input_ids.shape[1]:]
                    prediction=tokenizer.decode(gen[0],skip_special_tokens=True)
                    record={"id":item["id"],"seed":seed,"block_length":block,"response":prediction,
                            "reference":item.get("reference"),"elapsed_s":duration,"generated_tokens":gen.shape[1]}
                    f.write(json.dumps(record,ensure_ascii=False)+"\n");f.flush()
    print("Saved genuine model generations:",out/"generations.jsonl")

if __name__=="__main__":main()
