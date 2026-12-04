"""Evaluate real ARFP outputs against pre-registered face-embedding thresholds.

Input JSONL: one row per consented identity/image/trial:
{"sample_id":str,"seed":int,"attack":str,
 "protected_similarity":float,"authorized_similarity":float,
 "unprotected_similarity":float}
Similarities must be computed with a documented frozen face-recognition system.
The script does not generate faces, fabricate embeddings, or claim privacy
falsification without original checkpoints and matched threat model.
"""
import argparse
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from research.registry import ROOT
from research.evidence import sha256

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measurements",type=Path,required=True)
    p.add_argument("--threshold",type=float,required=True,help="Pre-registered verification similarity threshold")
    p.add_argument("--encoder-name",required=True)
    p.add_argument("--run-id",default="arfp_restoration_audit")
    a=p.parse_args()
    if not -1<=a.threshold<=1:p.error("Cosine similarity threshold outside [-1,1]")
    if not a.measurements.is_file():p.error("Missing real measured ARFP pairs")
    rows=[json.loads(l) for l in a.measurements.read_text().splitlines() if l.strip()]
    if not rows:raise ValueError("No evaluation records")
    keys=set()
    for r in rows:
        key=(r["sample_id"],r["seed"],r["attack"])
        if key in keys:raise ValueError(f"Duplicate measurement {key}")
        keys.add(key)
        for k in ("protected_similarity","authorized_similarity","unprotected_similarity"):
            if not np.isfinite(r[k]) or not -1.00001<=r[k]<=1.00001:raise ValueError(f"Bad cosine: {k}")
    metrics={}
    for attack in sorted({r["attack"] for r in rows}):
        rr=[r for r in rows if r["attack"]==attack]
        metrics[attack]={"n":len(rr),
          "unauthorized_match_rate":float(np.mean([r["protected_similarity"]>=a.threshold for r in rr])),
          "authorized_match_rate":float(np.mean([r["authorized_similarity"]>=a.threshold for r in rr])),
          "unprotected_match_rate":float(np.mean([r["unprotected_similarity"]>=a.threshold for r in rr]))}
    out=ROOT/"runs"/a.run_id
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    payload={"threshold":a.threshold,"encoder":a.encoder_name,"by_attack":metrics,
             "source_sha256":sha256(a.measurements),
             "status":"measured_restoration_eval_only; exact_author_model_and_threat_model_must_be_verified"}
    (out/"summary.json").write_text(json.dumps(payload,indent=2)+"\n")
    print(json.dumps(payload,indent=2))

if __name__=="__main__":main()
