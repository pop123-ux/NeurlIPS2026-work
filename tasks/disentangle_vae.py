#!/usr/bin/env python3
"""Real dSprites diagonal-vs-full Gaussian posterior beta-VAE comparison.

Independent implementation of the official 2410.22559 Figure 6 empirical
question. THIS IS NOT AN EXACT AUTHOR REPRODUCTION until architecture,
beta weighting, training data, MIG and AAS protocols are matched.

Trains VAE models on the original dSprites image/latent factor dataset,
computes MIG on real factor labels, and records loss curves and checkpoints.
AAS is NOT computed, because its paper-specific definition requires careful
verification. The independently reported 'axis_proxy' is NOT paper AAS.
"""
from __future__ import annotations
import argparse
import json
import random
import time
from pathlib import Path
import numpy as np
from research.registry import ROOT
from research.evidence import sha256,freeze

def plan(profile):
    if profile=="pilot":
        return [(p,b,10) for p in ("diag","full") for b in (0.001,1.0)]
    return [(p,b,s) for p in ("diag","full") for b in (0.001,0.01,0.1,1.0) for s in (10,11,12,13,14)]

def build_model(dim,posterior,torch):
    from torch import nn
    import torch.nn.functional as F
    class VAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc=nn.Sequential(nn.Conv2d(1,32,4,2,1),nn.ReLU(),
              nn.Conv2d(32,32,4,2,1),nn.ReLU(),nn.Conv2d(32,64,4,2,1),
              nn.ReLU(),nn.Conv2d(64,64,4,2,1),nn.ReLU(),nn.Flatten(),
              nn.Linear(1024,256),nn.ReLU())
            self.mu=nn.Linear(256,dim)
            self.cov=nn.Linear(256,dim if posterior=="diag" else dim*(dim+1)//2)
            self.dec=nn.Sequential(nn.Linear(dim,1024),nn.ReLU(),nn.Unflatten(1,(64,4,4)),
                nn.ConvTranspose2d(64,64,4,2,1),nn.ReLU(),
                nn.ConvTranspose2d(64,32,4,2,1),nn.ReLU(),
                nn.ConvTranspose2d(32,32,4,2,1),nn.ReLU(),
                nn.ConvTranspose2d(32,1,4,2,1))
            self.posterior=posterior
        def encode(self,x):
            h=self.enc(x)
            return self.mu(h),self.cov(h)
        def forward(self,x):
            mean,raw=self.encode(x)
            if self.posterior=="diag":
                logvar=raw.clamp(-12.,12.)
                eps=torch.randn_like(mean)
                z=mean+torch.exp(0.5*logvar)*eps
                kl=0.5*(logvar.exp()+mean.square()-1-logvar).sum(-1).mean()
            else:
                b,d=mean.shape
                L=raw.new_zeros((b,d,d))
                i,j=torch.tril_indices(d,d,device=raw.device)
                L[:,i,j]=raw
                ii=torch.arange(d,device=raw.device)
                L[:,ii,ii]=F.softplus(L[:,ii,ii])+1e-4
                eps=torch.randn_like(mean)
                z=mean+torch.bmm(L,eps.unsqueeze(-1)).squeeze(-1)
                trace=L.square().sum((-1,-2))
                logdet=2*torch.log(L[:,ii,ii]).sum(-1)
                kl=0.5*(trace+mean.square().sum(-1)-d-logdet).mean()
            logits=self.dec(z)
            reconstruction=F.binary_cross_entropy_with_logits(
                logits,x,reduction="none").flatten(1).sum(-1).mean()
            return reconstruction,kl
    return VAE()

def metrics_mig(encoded,factors,n_bins=20):
    from sklearn.metrics import mutual_info_score
    dim=encoded.shape[1];f=factors.shape[1]
    result=np.zeros((dim,f),dtype=float)
    for i in range(dim):
        edges=np.unique(np.quantile(encoded[:,i],np.linspace(0,1,n_bins+1))[1:-1])
        quantized=np.digitize(encoded[:,i],edges)
        for j in range(f):
            result[i,j]=mutual_info_score(quantized,factors[:,j])
    entropy=np.array([max(mutual_info_score(factors[:,j],factors[:,j]),1e-12) for j in range(f)])
    normalized=result/entropy.reshape(1,-1)
    sorted_mi=np.sort(normalized,axis=0)[::-1]
    gaps=sorted_mi[0]-sorted_mi[1]
    return {"mig":float(gaps.mean()),
            "axis_proxy_not_AAS":float(sorted_mi[0].mean()),
            "mig_by_factor":gaps.tolist(),"normalized_mi":normalized.tolist()}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=ROOT/"inputs"/"dsprites.npz")
    p.add_argument("--profile",choices=["pilot","full"],default="pilot")
    p.add_argument("--train-samples",type=int,default=None)
    p.add_argument("--eval-samples",type=int,default=None)
    p.add_argument("--steps",type=int,default=None)
    p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--latent-dim",type=int,default=10)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--run-id",default="dsprites_beta_vae")
    p.add_argument("--device",default="cuda")
    p.add_argument("--execute",action="store_true")
    args=p.parse_args()
    jobs=plan(args.profile)
    steps=args.steps or (2000 if args.profile=="full" else 100)
    train_n=args.train_samples or (160000 if args.profile=="full" else 20000)
    eval_n=args.eval_samples or (10000 if args.profile=="full" else 3000)
    print("Real dSprites jobs:",len(jobs),"steps/model:",steps,"train/eval subset:",train_n,eval_n)
    print("Independent approximation of Figure 6, NOT exact full authors' hyperparameters")
    if not args.execute:return
    if not args.dataset.exists():raise FileNotFoundError("Run python scripts/fetch_dsprites.py first")
    import torch
    from torch.utils.data import DataLoader,TensorDataset
    torch.set_num_threads(2)
    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("GPU requested but unavailable")
    source_hash=sha256(args.dataset)
    with np.load(args.dataset,allow_pickle=False) as ds:
        imgs=ds["imgs"]
        factors=ds["latents_classes"][:,1:]
    if imgs.ndim!=3 or imgs.shape[1:]!=(64,64) or factors.shape[1]!=5:
        raise ValueError("Unexpected dSprites image or factor structure")
    if train_n+eval_n>len(imgs):
        raise ValueError("Requested data subset exceeds real dataset length")
    indices=np.random.default_rng(2606).permutation(len(imgs))
    tr=indices[:train_n];ev=indices[train_n:train_n+eval_n]
    # Materialize selected images only: original npz archive remains unchanged.
    xtr=torch.as_tensor(imgs[tr].astype("float32")).unsqueeze(1)
    xev=torch.as_tensor(imgs[ev].astype("float32")).unsqueeze(1)
    fe=factors[ev]
    folder=ROOT/"runs"/args.run_id
    folder.mkdir(exist_ok=True,parents=True)
    freeze(folder)
    (folder/"protocol.json").write_text(json.dumps({
        "dataset_sha256":source_hash,"source_url":
        "https://github.com/google-deepmind/dsprites-dataset",
        "target_paper":"2410.22559",
        "implementation":"independent beta-VAE diagonal vs full Cholesky covariance",
        "reported_metrics":"real MIG and an independent axis_proxy, NOT paper AAS",
        "training_steps":steps,"train_samples":train_n,"eval_samples":eval_n,
        "batch_size":args.batch_size,"posterior_betas_seeds":jobs,
        "reproducibility_scope":"Figure 6-inspired; not yet exact architecture and loss parity"
    },indent=2)+"\n")
    output=[]
    for posterior,beta,seed in jobs:
        name=f"{posterior}_beta{beta:g}_seed{seed}"
        runfolder=folder/name;runfolder.mkdir(exist_ok=True)
        metric_path=runfolder/"metrics.json"
        if metric_path.exists():
            output.append(json.loads(metric_path.read_text()));print("SKIP complete:",name)
            continue
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
        model=build_model(args.latent_dim,posterior,torch).to(args.device)
        opt=torch.optim.Adam(model.parameters(),lr=args.lr)
        loader=DataLoader(TensorDataset(xtr),batch_size=args.batch_size,shuffle=True,
                          num_workers=0,pin_memory=(args.device=="cuda"),drop_last=True)
        itr=iter(loader);log=[];start=time.monotonic()
        model.train()
        for step in range(1,steps+1):
            try:(xb,)=next(itr)
            except StopIteration:
                itr=iter(loader);(xb,)=next(itr)
            xb=xb.to(args.device,non_blocking=True)
            opt.zero_grad(set_to_none=True)
            recon,kl=model(xb)
            loss=recon+beta*kl
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite VAE loss")
            loss.backward();opt.step()
            if step==1 or step%50==0 or step==steps:
                log.append({"step":step,"loss":float(loss.item()),
                            "recon":float(recon.item()),"kl":float(kl.item())})
        model.eval();encoded=[]
        with torch.no_grad():
            for (xb,) in DataLoader(TensorDataset(xev),batch_size=256):
                mean,_=model.encode(xb.to(args.device));encoded.append(mean.cpu().numpy())
        matrix=np.concatenate(encoded)
        metric=metrics_mig(matrix,fe)
        result={"posterior":posterior,"beta":beta,"seed":seed,"steps":steps,
                "time_seconds":time.monotonic()-start,"mig":metric["mig"],
                "axis_proxy_not_AAS":metric["axis_proxy_not_AAS"],
                "final_loss":log[-1],"training_log":log,
                "source_dataset_sha256":source_hash,
                "scientific_scope":"independent implementation; paper-specific AAS NOT computed"}
        (runfolder/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
        torch.save({"state_dict":model.cpu().state_dict(),"config":{
            "latent_dim":args.latent_dim,"posterior":posterior,"beta":beta,"seed":seed}},
            runfolder/"checkpoint.pt")
        output.append(result)
        print(name,"MIG",round(result["mig"],4),"seconds",round(result["time_seconds"],1),flush=True)
    (folder/"summary.json").write_text(json.dumps({
        "paper_id":"2410.22559","run_id":args.run_id,"profile":args.profile,
        "measurements":output,"n_completed":len(output),
        "status":"measured independent dSprites VAE test; NOT matched paper reproduction"
    },indent=2)+"\n")
    print("Saved genuine beta-VAE evidence:",folder/"summary.json")

if __name__=="__main__":main()
