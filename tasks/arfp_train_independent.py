#!/usr/bin/env python3
"""Private-data trainer for independent ARFP-like PyTorch research reconstruction.

This is NOT a paper-verified implementation; author used TensorFlow.
No automatic face downloads or HF uploads. Requires a pretrained frozen encoder.
"""
from __future__ import annotations
import argparse, hashlib, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from arfp_reference import model_set, arat_train_step, Weights


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--train-npz',type=Path,required=True,help='Private licensed array: x [N,3,112,112], float32 [-1,1]')
    ap.add_argument('--encoder-torchscript',type=Path,required=True)
    ap.add_argument('--license-record',type=Path,required=True,help='Private text proving consent/data use permission')
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--ablation',choices=['full','no_arat'],required=True)
    ap.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    ap.add_argument('--epochs',type=int,default=1)
    ap.add_argument('--batch-size',type=int,default=16)
    ap.add_argument('--max-batches',type=int,default=10)
    ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--channels',type=int,default=32)
    ap.add_argument('--depth',type=int,default=3)
    ap.add_argument('--execute',action='store_true')
    args=ap.parse_args(argv)
    if args.output.exists():ap.error('Output exists; runs are immutable')
    if min(args.epochs,args.batch_size,args.max_batches,args.channels,args.depth)<1:
        ap.error('All compute parameters must be positive')
    for filename in (args.train_npz,args.encoder_torchscript,args.license_record):
        if not filename.is_file():ap.error(f'Missing prerequisite: {filename}')
    if not args.license_record.read_text().strip():ap.error('License/consent record is blank')
    print('Independent reimplementation; NOT author checkpoint or verified Table 3.')
    print('Plan',args.ablation,args.epochs,'epoch(s), at most',args.max_batches,'batches per epoch')
    if not args.execute:return
    if args.device=='cuda' and not torch.cuda.is_available():ap.error('CUDA unavailable')
    np.random.seed(args.seed);random.seed(args.seed);torch.manual_seed(args.seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(args.seed)
    with np.load(args.train_npz,allow_pickle=False) as archive:
        if set(archive.files)!={'x'}:raise ValueError('NPZ must contain only x; no names, labels or PII')
        arr=archive['x']
    if (arr.ndim!=4 or arr.shape[1:]!=(3,112,112) or arr.shape[0]<args.batch_size
        or not np.isfinite(arr).all() or arr.min() < -1.001 or arr.max()>1.001):
        raise ValueError('Expected finite x [N,3,112,112] [-1,1]; N >= batch size')
    images=torch.from_numpy(arr.astype(np.float32,copy=False))
    encoder=torch.jit.load(str(args.encoder_torchscript),map_location=args.device).eval()
    for p in encoder.parameters():p.requires_grad_(False)
    with torch.no_grad():
        probe=encoder(torch.zeros(1,3,112,112,device=args.device))
        if not isinstance(probe,torch.Tensor) or probe.ndim<2:
            raise ValueError('Frozen face encoder must yield a batch of embeddings')
    p,r,d,a=model_set(channels=args.channels,depth=args.depth)
    p=p.to(args.device);r=r.to(args.device);d=d.to(args.device);a=a.to(args.device)
    opt_def=torch.optim.Adam([*p.parameters(),*r.parameters(),*d.parameters()],lr=2e-4)
    opt_a=torch.optim.Adam(a.parameters(),lr=1e-4)
    history=[]
    for epoch in range(args.epochs):
        permutation=torch.randperm(images.shape[0],generator=torch.Generator().manual_seed(args.seed+epoch))
        for step,ids in enumerate(permutation.split(args.batch_size)):
            if step>=args.max_batches:break
            if len(ids)<2:continue
            x=images[ids].to(args.device)
            # Ephemeral per-sample conditioning. Do not write real keys/nonces to disk.
            k=torch.randint(0,2,(len(ids),256),device=args.device).float()
            nonce=torch.randint(0,2,(len(ids),64),device=args.device).float()
            metrics=arat_train_step(x,k,nonce,p,r,d,a,encoder,opt_def,opt_a,
                    Weights(),enable_arat=args.ablation=='full')
            history.append({'epoch':epoch,'batch':step,**metrics})
    if not history:raise RuntimeError('No training batches executed')
    args.output.mkdir(parents=True)
    torch.save({'protector':p.cpu().state_dict(),'recovery':r.cpu().state_dict(),
                'nonce_decoder':d.cpu().state_dict(),'adversary':a.cpu().state_dict(),
                'architecture':{'channels':args.channels,'depth':args.depth,'alpha':0.05},
                'scope':'independent_pytorch_reconstruction_not_author_model'},
               args.output/'private_checkpoint.pt')
    cfg={k:(str(v) if isinstance(v,Path) else v) for k,v in vars(args).items()}
    # Avoid recording local path details that may identify subjects.
    for field in ('train_npz','encoder_torchscript','license_record'):cfg[field]='PRIVATE_REDACTED'
    manifest={'paper':'2605.01217','status':'independent_reconstruction_not_paper_reproduction',
              'not_a_table3_claim':True,'steps':len(history),'config':cfg,
              'hashes':{'private_train_npz':sha256(args.train_npz),
                        'face_encoder':sha256(args.encoder_torchscript),
                        'license_record_private':sha256(args.license_record)},
              'software':{'torch':torch.__version__,'numpy':np.__version__}}
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (args.output/'loss_history.json').write_text(json.dumps(history,indent=2)+'\n')
    print(json.dumps({'status':manifest['status'],'steps':len(history),'output':str(args.output)},indent=2))

if __name__=='__main__':main()