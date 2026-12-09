#!/usr/bin/env python3
"""Aggregate genuine ARFP measurements; never synthesize protection scores."""
import argparse
import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path

REQUIRED={"sample_id","identity_id","seed","attack","class","protected_similarity","post_attack_similarity"}
OPTIONAL={"authorized_similarity","nonce_ber","psnr","ssim","lpips"}
CLASSES={"restoration","benign","tamper","wrong_key","authorized","unmodified"}

def finite(value,label,low=None,high=None):
    if isinstance(value,bool) or not isinstance(value,(float,int)) or not math.isfinite(value):
        raise ValueError(f"{label} must be finite numeric")
    if (low is not None and value<low) or (high is not None and value>high):
        raise ValueError(f"{label} out of range")
    return float(value)

def validate(rows):
    if not rows: raise ValueError("No observations")
    seen=set()
    for i,r in enumerate(rows):
        if not isinstance(r,dict): raise ValueError(f"row {i}: expected object")
        if REQUIRED-r.keys(): raise ValueError(f"row {i}: missing {sorted(REQUIRED-r.keys())}")
        if r.keys()-REQUIRED-OPTIONAL:
            raise ValueError(f"row {i}: prohibited/unexpected fields {sorted(r.keys()-REQUIRED-OPTIONAL)}")
        for field in ("sample_id","identity_id","attack"):
            if not isinstance(r[field],str) or not r[field] or len(r[field])>128:
                raise ValueError(f"row {i}: invalid {field}")
        if r["class"] not in CLASSES: raise ValueError(f"row {i}: invalid class")
        if type(r["seed"]) is not int or r["seed"]<0: raise ValueError(f"row {i}: invalid seed")
        key=(r["sample_id"],r["seed"],r["attack"])
        if key in seen: raise ValueError(f"duplicate measurement {key}")
        seen.add(key)
        for k in ("protected_similarity","post_attack_similarity","authorized_similarity"):
            if k in r and r[k] is not None: finite(r[k],k,-1,1)
        for k in ("nonce_ber","ssim"):
            if k in r and r[k] is not None: finite(r[k],k,0,1)
        for k in ("psnr","lpips"):
            if k in r and r[k] is not None: finite(r[k],k,0)

def avg(values):
    return sum(values)/len(values) if values else None

def cluster_ci(rows,measure,draws=2000):
    """95% percentile bootstrap over independent pseudonymous people."""
    groups=defaultdict(list)
    for r in rows: groups[r["identity_id"]].append(r)
    ids=sorted(groups)
    if len(ids)<2: return None
    rng=random.Random(90210)
    samples=[]
    for _ in range(draws):
        sample=[r for _ in ids for r in groups[rng.choice(ids)]]
        samples.append(avg([measure(r) for r in sample]))
    samples.sort()
    return [samples[int((draws-1)*.025)],samples[int((draws-1)*.975)]]

def analyze(rows,threshold,nonce_threshold=None,bootstraps=2000):
    finite(threshold,"verification threshold",-1,1)
    if nonce_threshold is not None: finite(nonce_threshold,"nonce threshold",0,1)
    validate(rows)
    groups=defaultdict(list)
    for r in rows: groups[(r["attack"],r["class"])].append(r)
    report=[]
    for (attack,category),rr in sorted(groups.items()):
        before=lambda r: float(r["protected_similarity"]<threshold)
        after=lambda r: float(r["post_attack_similarity"]<threshold)
        delta=lambda r: after(r)-before(r)
        ber=[r["nonce_ber"] for r in rr if r.get("nonce_ber") is not None]
        auth=[r["authorized_similarity"] for r in rr if r.get("authorized_similarity") is not None]
        report.append({
          "attack":attack,"class":category,"n":len(rr),
          "identities":len({r["identity_id"] for r in rr}),
          "seeds":sorted({r["seed"] for r in rr}),
          "proxy_psr_before":avg([before(r) for r in rr]),
          "proxy_psr_after":avg([after(r) for r in rr]),
          "proxy_psr_change":avg([delta(r) for r in rr]),
          "proxy_psr_change_ci95_clustered":cluster_ci(rr,delta,bootstraps),
          "authorized_accept_rate":avg([float(s>=threshold) for s in auth]),
          "authorized_measurements":len(auth),"mean_nonce_ber":avg(ber),
          "ber_measurements":len(ber),
          "tamper_flag_rate":None if nonce_threshold is None or not ber else
             avg([float(b>=nonce_threshold) for b in ber])
        })
    return report

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measurements",type=Path,required=True)
    p.add_argument("--protocol",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--bootstraps",type=int,default=2000)
    args=p.parse_args(argv)
    if args.output.exists(): p.error("Output already exists; choose an immutable new run ID")
    if not 200<=args.bootstraps<=10000: p.error("bootstraps must be 200–10000")
    cfg=json.loads(args.protocol.read_text(encoding="utf-8"))
    for name in ("encoder","encoder_revision","dataset_provenance","threshold_source",
                 "attack_protocol","model_provenance"):
        if not isinstance(cfg.get(name),str) or not cfg[name].strip():
            p.error(f"Missing protocol field {name}")
    if cfg.get("real_author_model") is not True:
        p.error("Only genuine ARFP-model measurements are allowed")
    if cfg.get("permission_to_evaluate") is not True:
        p.error("Consen(t)/license confirmation required")
    rows=[json.loads(line) for line in args.measurements.read_text(encoding="utf-8").splitlines()
          if line.strip()]
    metrics=analyze(rows,cfg["verification_threshold"],cfg.get("nonce_ber_threshold"),
                    args.bootstraps)
    args.output.mkdir(parents=True)
    sha=lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    result={
      "paper_id":"2605.01217","status":"measured_analysis_not_claim_verdict",
      "is_original_paper_reproduction":bool(cfg.get("original_paper_protocol_matched") is True
                                          and cfg.get("registered_claim_exactly_verified") is True),
      "claim_verdict":"inconclusive_pending_exact_registered_claim_and_independent_review",
      "caveat":"Proxy PSR = fraction failing a fixed similarity threshold; match original PSR before comparison.",
      "n_records":len(rows),"n_identities":len({r["identity_id"] for r in rows}),
      "protocol":cfg,
      "sha256":{"measurements":sha(args.measurements),"protocol":sha(args.protocol)},
      "metrics":metrics
    }
    (args.output/"summary.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    fields=list(metrics[0].keys())
    with (args.output/"metrics.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for row in metrics:
            writer.writerow({k:json.dumps(v) if isinstance(v,list) else v for k,v in row.items()})
    print(json.dumps({"records":len(rows),"conditions":len(metrics),"path":str(args.output),
                      "claim_verdict":result["claim_verdict"]},indent=2))

if __name__=="__main__":
    main()
