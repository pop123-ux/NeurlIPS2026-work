"""Jacobian-SVD diagnostics on an ACTUAL pretrained differentiable decoder.

Expects torch.jit.load-compatible decoder and real latent codes .npy [N,D].
Do not interpret failed C1/C2 heuristic as refuting the paper's theorem:
assumptions, smoothness, coordinate gauge and estimation need verification.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from research.registry import ROOT
from research.evidence import sha256

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--decoder",type=Path,required=True,help="Real pretrained TorchScript decoder")
    p.add_argument("--latent-codes",type=Path,required=True,help="Real inferred latents, N x D .npy")
    p.add_argument("--max-samples",type=int,default=32)
    p.add_argument("--run-id",default="decoder_jacobian")
    a=p.parse_args()
    import torch
    if not a.decoder.is_file() or not a.latent_codes.is_file():
        p.error("Decoder and latent codes both required")
    model=torch.jit.load(str(a.decoder),map_location="cpu").eval().to(torch.float64)
    z=np.load(a.latent_codes,allow_pickle=False)
    if z.ndim!=2 or len(z)<1:raise ValueError("Latent codes must be [N,D]")
    vals=[]
    for i,arr in enumerate(z[:a.max_samples]):
        latent=torch.tensor(arr,dtype=torch.float64,requires_grad=True)
        def f(inp):
            out=model(inp.unsqueeze(0))
            if isinstance(out,(tuple,list)):out=out[0]
            return out.reshape(-1)
        J=torch.autograd.functional.jacobian(f,latent,vectorize=False)
        if not torch.isfinite(J).all():raise ValueError(f"Nonfinite Jacobian at {i}")
        U,S,Vh=torch.linalg.svd(J,full_matrices=False)
        d=J.shape[1]
        rows=Vh[:d]
        # Axis concentration is a *diagnostic*, not the paper's exact condition C1.
        concentration=float(rows.abs().amax(dim=1).mean().item())
        cond=float(S.max()/S.min().clamp_min(1e-12))
        vals.append({"sample":i,"singular_values":S.tolist(),
                     "right_singular_axis_concentration":concentration,
                     "condition_number":cond})
    out=ROOT/"runs"/a.run_id
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    result={"decoder_sha256":sha256(a.decoder),"codes_sha256":sha256(a.latent_codes),
      "n":len(vals),"mean_axis_concentration":float(np.mean([v["right_singular_axis_concentration"] for v in vals])),
      "status":"exploratory_Jacobian_SVD_only_not_a_theorem_falsification",
      "samples":vals}
    (out/"jacobian_diagnostics.json").write_text(json.dumps(result,indent=2)+"\n")
    print("Jacobian diagnostics:",out/"jacobian_diagnostics.json")

if __name__=="__main__":main()
