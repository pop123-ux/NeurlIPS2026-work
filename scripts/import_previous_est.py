"""Import prior ACTUAL EST and TFN/MACE five-seed archives into a clean evidence CSV.

No checkpoints are committed; don't copy private paths or raw face data to public
spaces. Report raw argmax accuracy AND numerical-margin diagnostics separately.
"""
import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path
import pandas as pd
from research.evidence import sha256

def from_zip(path,inner):
    with zipfile.ZipFile(path) as z:
        if inner not in z.namelist():
            raise ValueError(f"{path} missing {inner}; got {z.namelist()[:20]}")
        return pd.read_csv(io.BytesIO(z.read(inner)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--est-zip",type=Path,required=True)
    p.add_argument("--baseline-zip",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    est=from_zip(a.est_zip,"per_seed_results.csv")
    base=from_zip(a.baseline_zip,"baseline_per_seed_results.csv")
    evidence=[]
    for _,r in est.iterrows():
        if str(r["operation"]).lower()!="est":continue
        common={"paper_id":"2505.23086","model":"EST","seed":int(r["seed"]),
                "protocol":f"n={int(r['fold'])}; L=1; two fixed orientation training examples; no held-out test",
                "source":a.est_zip.name}
        evidence.append({**common,"metric":"train_accuracy_pct","value":float(r["train_accuracy_pct"])})
        evidence.append({**common,"metric":"logit_margin","value":float(r["final_margin"])})
        evidence.append({**common,"metric":"feature_gap","value":float(r["feature_gap"])})
    for _,r in base.iterrows():
        if str(r["readout"])!="original":continue
        common={"paper_id":"2505.23086","model":str(r["model"]),"seed":int(r["seed"]),
                "protocol":f"n={int(r['fold'])}; L=1; original pooling readout; same two training graphs",
                "source":a.baseline_zip.name}
        evidence.append({**common,"metric":"raw_argmax_train_accuracy_pct","value":float(r["final_accuracy_pct"])})
        evidence.append({**common,"metric":"logit_margin","value":float(r["final_margin"])})
        evidence.append({**common,"metric":"feature_gap","value":float(r["feature_gap"])})
        # Numerical criterion is a diagnostic only, never silently redefine published accuracy.
        substantive=(float(r["final_accuracy_pct"])==100.0 and
                     float(r["final_margin"])>1e-6 and float(r["final_cross_entropy"])<0.6)
        evidence.append({**common,"metric":"clear_separation_boolean","value":float(substantive)})
    out=pd.DataFrame(evidence)
    if out.empty:raise ValueError("No matching measured results")
    if out.duplicated(subset=["paper_id","model","seed","metric","protocol"]).any():
        raise ValueError("Duplicate evidence rows")
    a.output.parent.mkdir(exist_ok=True,parents=True)
    out.to_csv(a.output,index=False)
    manifest={"source_est_archive_sha256":sha256(a.est_zip),
              "source_baseline_archive_sha256":sha256(a.baseline_zip),
              "output_csv_sha256":sha256(a.output),"rows":len(out),
              "critical_caveat":"baseline 100% argmax can reflect ~1e-16 ties; preserve raw and diagnostic separately",
              "all_accuracy_is_training_accuracy":True}
    a.output.with_suffix(".manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(manifest,indent=2))

if __name__=="__main__":main()
