#!/usr/bin/env python3
"""Actual degree-1 TFN/MACE models on Junyi An's exact two-graph symmetry task.

The model classes and layers are imported unmodified from the ORIGINAL
chaitjo/geometric-gnn-dojo commit. Uses the author's real graph generator.
This is a MATCHED study, not a claim that the EST authors' unreleased TFN/MACE
configuration has been recovered. All accuracies are in-sample, on two graphs.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib
import importlib.util
import json
import random
import subprocess
import sys
import time
import types
import zipfile
from pathlib import Path
from research.registry import ROOT
from research.evidence import sha256,freeze

REPO="https://github.com/chaitjo/geometric-gnn-dojo.git"
COMMIT="e1c710ec8016cabe547f696bfc9cfdc259a46b91"

def plan(folds,models,seeds,readouts):
    return [(n,m,s,r) for n in folds for m in models for r in readouts for s in seeds]

def setup_scatter():
    try:
        import torch_scatter
        from torch_scatter import scatter,scatter_sum
        return "native"
    except (ImportError,OSError):
        import torch
        shim=types.ModuleType("torch_scatter")
        shim.__spec__=importlib.util.spec_from_loader("torch_scatter",loader=None)
        shim.__version__="index_add_gradient_compatible"
        def scatter(src,index,dim=0,out=None,dim_size=None,reduce="sum"):
            if reduce not in ("sum","add"):raise NotImplementedError("sum-only fallback")
            dim=dim if dim>=0 else src.ndim+dim
            if index.ndim!=1:raise NotImplementedError("Only 1-D graph indices supported")
            if src.shape[dim]!=index.numel():raise ValueError("Scatter index shape mismatch")
            if out is None:
                shape=list(src.shape)
                shape[dim]=int(dim_size) if dim_size is not None else (int(index.max())+1 if index.numel() else 0)
                out=src.new_zeros(shape)
            return out.index_add(dim,index.long(),src)
        def scatter_sum(src,index,dim=-1,out=None,dim_size=None):
            return scatter(src,index,dim,out,dim_size,"sum")
        shim.scatter=scatter
        shim.scatter_sum=scatter_sum
        sys.modules["torch_scatter"]=shim
        return "portable_torch_index_add_sum"

def prepare_author(archive):
    root=ROOT/"vendor"/"est_baseline_author"/"est_rotsym_repro"
    if (root/"viz"/"run_rotsym.py").is_file():return root
    if not Path(archive).is_file():raise FileNotFoundError(archive)
    with zipfile.ZipFile(archive) as z:
        for i in z.infolist():
            name=Path(i.filename)
            if name.is_absolute() or ".." in name.parts:raise ValueError("Unsafe ZIP path")
        z.extractall(root.parent)
    if not (root/"viz"/"run_rotsym.py").is_file():raise RuntimeError("Missing author generator")
    return root

def prepare_baseline_repo():
    repo=ROOT/"vendor"/"geometric-gnn-dojo"
    if not (repo/".git").exists():
        subprocess.run(["git","clone","--quiet",REPO,str(repo)],check=True)
    subprocess.run(["git","-C",str(repo),"checkout","--quiet",COMMIT],check=True)
    actual=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()
    if actual!=COMMIT:raise RuntimeError("Incorrect baseline source commit")
    return repo

def baseline_classes(repo):
    pkg=types.ModuleType("models")
    pkg.__path__=[str(repo/"models")]
    pkg.__package__="models"
    pkg.__spec__=importlib.util.spec_from_loader("models",loader=None,is_package=True)
    sys.modules["models"]=pkg
    return {"tfn":importlib.import_module("models.tfn").TFNModel,
            "mace":importlib.import_module("models.mace").MACEModel}

def set_seed(seed,torch,np):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True

def center_pool(features,batch_index,torch):
    first=torch.cat([batch_index.new_ones(1,dtype=torch.bool),
                     batch_index[1:]!=batch_index[:-1]])
    return features[first]

def create_model(name,readout,classes,torch,device):
    kwargs=dict(max_ell=1,num_layers=1,emb_dim=32,in_dim=1,out_dim=2,
                equivariant_pred=True,aggr="sum",pool="sum")
    if name=="mace":kwargs["correlation"]=2
    model=classes[name](**kwargs).to(device=device,dtype=torch.float64)
    if readout=="center":
        model.pool=lambda h,b: center_pool(h,b,torch)
    return model

def evaluate(model,batch,torch,F):
    old=model.pool
    captured=[]
    def wrapper(h,b):
        values=old(h,b)
        captured.append(values.detach())
        return values
    model.pool=wrapper
    try:
        with torch.no_grad():logits=model(batch)
    finally:
        model.pool=old
    if logits.shape!=(2,2):raise RuntimeError("Expected two graphs and 2 logits")
    true=batch.y
    margin=logits.gather(1,true[:,None])-logits.gather(1,(1-true)[:,None])
    gap=float((captured[0][1]-captured[0][0]).norm())
    norm=float(captured[0].norm(dim=1).mean().clamp_min(1e-30))
    return {"accuracy_pct":float((logits.argmax(1)==true).double().mean()*100),
            "cross_entropy":float(F.cross_entropy(logits,true)),
            "margin":float(margin.min()),"feature_gap":gap,
            "relative_feature_gap":gap/norm,"logits":logits.detach().cpu().tolist()}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",default=str(ROOT/"inputs"/"est_expressiveness.zip"))
    parser.add_argument("--folds",nargs="+",type=int,default=[3,10,100])
    parser.add_argument("--models",nargs="+",choices=["tfn","mace"],default=["tfn","mace"])
    parser.add_argument("--seeds",nargs="+",type=int,default=[0,1,2,3,4])
    parser.add_argument("--readouts",nargs="+",choices=["original","center"],default=["original"])
    parser.add_argument("--data-seed",type=int,default=0)
    parser.add_argument("--epochs",type=int,default=1500)
    parser.add_argument("--lr",type=float,default=3e-4)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--run-id",default="est_baselines")
    parser.add_argument("--execute",action="store_true")
    args=parser.parse_args()
    jobs=plan(args.folds,args.models,args.seeds,args.readouts)
    print("Genuine baseline model fits:",len(jobs))
    print("Original models from",REPO,"@ pinned",COMMIT)
    print("Author generator and SAME two training graphs; no held-out test.")
    if not args.execute:return
    if not Path(args.archive).is_file():raise FileNotFoundError(args.archive)
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch_geometric.data import Batch
    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(1)
    author=prepare_author(args.archive)
    repo=prepare_baseline_repo()
    backend=setup_scatter()
    classes=baseline_classes(repo)
    sys.path.insert(0,str(author))
    from viz.run_rotsym import create_rotsym_envs
    out=ROOT/"runs"/args.run_id
    out.mkdir(exist_ok=True,parents=True)
    freeze(out)
    info={"author_archive_sha256":sha256(args.archive),
          "task_generator_sha256":sha256(author/"viz"/"run_rotsym.py"),
          "baseline_repository":REPO,"baseline_commit":COMMIT,
          "source_tfn_sha256":sha256(repo/"models"/"tfn.py"),
          "source_mace_sha256":sha256(repo/"models"/"mace.py"),
          "aggregation_backend":backend,"configuration":vars(args),
          "scientific_scope":"two-example train-set fitting; matched but not authors' unreleased TFN/MACE script"}
    (out/"protocol.json").write_text(json.dumps(info,indent=2,default=str)+"\n")
    tasks={}
    for fold in args.folds:
        graphs=create_rotsym_envs(fold=fold,rng=random.Random(args.data_seed),dtype=torch.float64)
        if len(graphs)!=2 or [int(g.y) for g in graphs]!=[0,1]:
            raise RuntimeError("Unexpected author task geometry or labels")
        tasks[fold]=Batch.from_data_list(graphs).to(args.device)
    records=[]
    for fold,name,seed,readout in jobs:
        path=out/f"{name}_n{fold}_{readout}_seed{seed}"
        if (path/"metrics.json").is_file():
            records.append(json.loads((path/"metrics.json").read_text()))
            print("SKIP existing:",path)
            continue
        path.mkdir(exist_ok=True,parents=True)
        set_seed(seed,torch,np)
        model=create_model(name,readout,classes,torch,args.device)
        opt=torch.optim.Adam(model.parameters(),lr=args.lr)
        batch=tasks[fold]
        initial=evaluate(model,batch,torch,F)
        history=[]
        t0=time.monotonic()
        for step in range(1,args.epochs+1):
            model.train();opt.zero_grad(set_to_none=True)
            logits=model(batch);loss=F.cross_entropy(logits,batch.y)
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite loss")
            loss.backward();opt.step()
            if step==1 or step%25==0 or step>args.epochs-100 or step==args.epochs:
                model.eval()
                metrics=evaluate(model,batch,torch,F)
                history.append({"step":step,**metrics})
        final=evaluate(model,batch,torch,F)
        # Numerical criterion is a diagnostic only; keep raw argmax separately.
        substantial=(final["margin"]>1e-6 and final["cross_entropy"]<0.6)
        result={"fold":fold,"model":name.upper(),"seed":seed,"readout":readout,
                "epochs":args.epochs,"lr":args.lr,"data_seed":args.data_seed,
                "initial":initial,"final":final,"history":history,
                "substantial_separation_diagnostic":substantial,
                "elapsed_seconds":time.monotonic()-t0,"train_equals_eval":True}
        (path/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
        torch.save({"state_dict":model.cpu().state_dict(),"model":name,
                    "fold":fold,"seed":seed,"readout":readout},path/"checkpoint.pt")
        records.append(result)
        print(name,fold,seed,readout,"accuracy",final["accuracy_pct"],
              "margin",final["margin"],flush=True)
    (out/"summary.json").write_text(json.dumps({"paper_id":"2505.23086",
       "n_completed":len(records),"n_planned":len(jobs),
       "scientific_scope":"matched in-sample controls; any apparent 100% must pass numerical diagnostics",
       "records":records},indent=2)+"\n")

if __name__=="__main__":main()
