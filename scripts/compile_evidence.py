#!/usr/bin/env python3
"""Aggregate REAL paper outputs into uniform evidence; do not infer missing metrics.

Outputs: outputs/all_evidence.csv, outputs/evidence_manifest.json, and
outputs/scorecard.md. Never publishes or modifies measured source files.
"""
import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from research.registry import ROOT,load
from research.evidence import sha256

COLUMNS=["paper_id","model","seed","metric","value","protocol","source"]
PAPERS={p["arxiv_id"]:p for p in load()["papers"]}

def add(rows,pid,model,seed,metric,val,protocol,source):
    if val is None:return
    try:value=float(val)
    except (ValueError,TypeError):return
    if not np.isfinite(value):return
    rows.append(dict(paper_id=pid,model=str(model),seed=int(seed),
                     metric=str(metric),value=value,protocol=str(protocol),
                     source=str(source)))

def add_est(rows):
    path=ROOT/"outputs"/"est_evidence.csv"
    if path.is_file():
        df=pd.read_csv(path)
        if set(COLUMNS).issubset(df.columns):
            for r in df[COLUMNS].to_dict("records"):
                add(rows,r["paper_id"],r["model"],r["seed"],r["metric"],r["value"],r["protocol"],r["source"])
    for folder in (ROOT/"runs").glob("*est*"):
        for jsonpath in folder.glob("**/raw_results.json"):
            try:doc=json.loads(jsonpath.read_text())
            except Exception:continue
            for r in doc.get("records",[]):
                fin=r.get("final",{})
                pid="2505.23086"
                tag=jsonpath.parent.name
                if "selfonly" in tag:label="EST-selfonly"
                else:label=r.get("operation","EST").upper()
                protocol=(f"n={r.get('fold')}; L=1; data_seed={r.get('data_seed')}; "
                          f"grid/gain={r.get('gain')}; author-two-graph IN-SAMPLE fit; folder={tag}")
                source=str(jsonpath.relative_to(ROOT))
                for metric,key in (("train_accuracy_pct","accuracy_pct"),
                                   ("logit_margin","minimum_logit_margin"),
                                   ("feature_gap","feature_gap"),
                                   ("cross_entropy","cross_entropy")):
                    add(rows,pid,label,r.get("seed",0),metric,fin.get(key),protocol,source)
                add(rows,pid,label,r.get("seed",0),"generic_equivariance_error",
                    r.get("operator",{}).get("generic_equivariance_relative_mean"),protocol,source)

def add_est_baselines(rows):
    for path in (ROOT/"runs").glob("campaign_est_baselines/summary.json"):
        doc=json.loads(path.read_text())
        for r in doc.get("records",[]):
            fold=r.get("fold")
            readout=r.get("readout")
            seed=r.get("seed")
            fin=r.get("final",{})
            src=str(path.relative_to(ROOT))
            protocol=(f"author graph n={fold}; original pinned baseline L=1; "
                      f"readout={readout}; same TWO TRAINING examples; not held-out")
            label=str(r.get("model","baseline")).upper()+"-"+str(readout)
            for metric,key in (("raw_argmax_train_accuracy_pct","accuracy_pct"),
                               ("logit_margin","margin"),
                               ("feature_gap","feature_gap"),
                               ("relative_feature_gap","relative_feature_gap"),
                               ("cross_entropy","cross_entropy")):
                add(rows,"2505.23086",label,seed,metric,fin.get(key),protocol,src)
            add(rows,"2505.23086",label,seed,
                "substantial_separation_diagnostic",
                int(bool(r.get("substantial_separation_diagnostic"))),protocol,src)

def add_remasking(rows):
    for folder in (ROOT/"runs").glob("campaign_remasking_*"):
        for rdir in folder.iterdir():
            if not rdir.is_dir():continue
            pattern=r"^(llada|dream)_(gsm8k|math500|humaneval|mbpp)_(fastdllm|wino|saber|cover)_block(\d+)_seed(\d+)$"
            match=re.match(pattern,rdir.name)
            if not match:continue
            model,benchmark,method,block,seed=match.groups()
            files=[p for p in (rdir/"upstream_results").rglob("*.jsonl")
                   if not p.name.endswith(("_ff.jsonl","_code_results.jsonl"))] if (rdir/"upstream_results").exists() else []
            # One author's main result file per config; reject ambiguity rather than double count.
            if len(files)!=1:continue
            observations=[]
            for line in files[0].read_text(encoding="utf-8").splitlines():
                if not line.strip():continue
                try:item=json.loads(line)
                except json.JSONDecodeError:continue
                if "steps" in item:observations.append(item)
            if not observations:continue
            protocol=f"official {model}/{benchmark}, {method}, block={block}, seed={seed}; author's steps counter"
            src=str(files[0].relative_to(ROOT))
            steps=[float(x["steps"]) for x in observations if isinstance(x.get("steps"),(int,float))]
            if steps:add(rows,"2606.12232",method,int(seed),"mean_author_steps",
                         np.mean(steps),protocol,src)
            correctness=[float(x["is_correct"]) for x in observations if isinstance(x.get("is_correct"),bool)]
            if len(correctness)==len(observations):
                add(rows,"2606.12232",method,int(seed),"accuracy_pct",
                    100*np.mean(correctness),protocol,src)
            add(rows,"2606.12232",method,int(seed),"evaluated_examples",
                len(observations),protocol,src)

def add_nbdiff(rows):
    for folder in (ROOT/"runs").glob("campaign_nbdiff_*"):
        path=folder/"generations.jsonl"
        if not path.exists():continue
        buckets=defaultdict(list)
        for line in path.read_text().splitlines():
            if not line.strip():continue
            r=json.loads(line)
            buckets[(int(r["seed"]),int(r["block_length"]))].append(r)
        for (seed,block),rr in buckets.items():
            protocol=f"NBDiff released checkpoint; block={block}; sampled prompt set; inference not training"
            src=str(path.relative_to(ROOT))
            add(rows,"2512.06776",f"NBDiff-block-{block}",seed,
                "mean_latency_seconds",np.mean([r["elapsed_s"] for r in rr]),protocol,src)
            add(rows,"2512.06776",f"NBDiff-block-{block}",seed,
                "mean_generated_tokens",np.mean([r["generated_tokens"] for r in rr]),protocol,src)
            valid=[r for r in rr if r.get("reference") is not None]
            if valid:
                score=np.mean([str(r["response"]).strip().casefold()==str(r["reference"]).strip().casefold() for r in valid])
                add(rows,"2512.06776",f"NBDiff-block-{block}",seed,"reference_exact_match_pct",100*score,
                    protocol+"; exact normalized text comparison",src)

def add_nbdiff_gsm8k(rows):
    for path in (ROOT/"runs").glob("campaign_nbdiff_*/gsm8k_evaluation.json"):
        doc=json.loads(path.read_text())
        for record in doc.get("summaries",[]):
            seed=int(record["seed"])
            block=int(record["block_length"])
            model=f"NBDiff-block-{block}"
            protocol=(f"real held-out GSM8K final numeric answer; "
                      f"model=NBDiff-7B; block={block}; seed={seed}; "
                      f"not original 7B training reproduction")
            src=str(path.relative_to(ROOT))
            add(rows,"2512.06776",model,seed,"gsm8k_final_numeric_accuracy_pct",
                record.get("gsm8k_final_numeric_accuracy_pct"),protocol,src)
            add(rows,"2512.06776",model,seed,"mean_inference_seconds",
                record.get("mean_inference_seconds"),protocol,src)

def add_ctc(rows):
    for path in (ROOT/"runs").glob("campaign_ctc_*/summary.json"):
        doc=json.loads(path.read_text())
        add(rows,"2601.22947","CTC-minus-CE",0,"paired_exact_match_delta",
            doc.get("ctc_minus_ce_exact_match"),"real paired saved model outputs; NOT training reproduction",
            str(path.relative_to(ROOT)))

def add_arfp(rows):
    for path in (ROOT/"runs").glob("campaign_arfp_*/summary.json"):
        doc=json.loads(path.read_text())
        for attack,metrics in doc.get("by_attack",{}).items():
            for metric in ("unauthorized_match_rate","authorized_match_rate","unprotected_match_rate"):
                add(rows,"2605.01217",f"ARFP-{attack}",0,metric,metrics.get(metric),
                    "actual frozen face encoder, user-provided comparisons; attack="+attack,
                    str(path.relative_to(ROOT)))

def add_disentangle(rows):
    for path in (ROOT/"runs").glob("campaign_disentangle_*/jacobian_diagnostics.json"):
        doc=json.loads(path.read_text())
        add(rows,"2410.22559","decoder-SVD",0,"axis_concentration_diagnostic",
            doc.get("mean_axis_concentration"),
            "actual decoder Jacobian; heuristic NOT a theorem falsification",
            str(path.relative_to(ROOT)))

def add_disentangle_vae(rows):
    for path in (ROOT/"runs").glob("campaign_disentangle_vae_*/summary.json"):
        doc=json.loads(path.read_text())
        for r in doc.get("measurements",[]):
            model=f"betaVAE-{r['posterior']}-beta{r['beta']}"
            protocol=f"genuine dSprites, independent architecture, steps={r['steps']}; NOT authors exact AAS"
            src=str(path.relative_to(ROOT))
            add(rows,"2410.22559",model,r["seed"],"discretized_MIG",r.get("mig"),protocol,src)
            add(rows,"2410.22559",model,r["seed"],"axis_proxy_not_AAS",r.get("axis_proxy_not_AAS"),protocol,src)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir",type=Path,default=ROOT/"outputs")
    args=parser.parse_args()
    evidence=[]
    add_est(evidence);add_est_baselines(evidence);add_remasking(evidence);add_nbdiff(evidence)
    add_nbdiff_gsm8k(evidence);add_ctc(evidence);add_arfp(evidence);add_disentangle(evidence)
    add_disentangle_vae(evidence)
    outdir=args.outdir;outdir.mkdir(exist_ok=True,parents=True)
    if not evidence:
        print("No measured results. Nothing was fabricated. Stage the actual EST result archives or run genuine experiments.")
        raise SystemExit(3)
    df=pd.DataFrame(evidence,columns=COLUMNS)
    df=df.drop_duplicates(subset=COLUMNS).sort_values(["paper_id","model","seed","metric","source"])
    target=outdir/"all_evidence.csv"
    df.to_csv(target,index=False)
    overview={}
    lines=["# Evidence scorecard","","**All data are actual imported experiment outputs, not a falsification verdict.**","",
           "| Paper | Measurements | Models/conditions | Seed values | Interpretative limitation |",
           "| --- | ---: | ---: | ---: | --- |"]
    for pid,paper in PAPERS.items():
        subset=df[df.paper_id==pid]
        note=("Two training graphs; no held-out test" if pid=="2505.23086" else
              "Real source needed; model-specific claim may not be reproduced")
        overview[pid]={"title":paper["title"],"rows":len(subset),
                       "models":sorted(subset.model.unique().tolist()) if len(subset) else [],
                       "seed_count":int(subset.seed.nunique()) if len(subset) else 0,
                       "not_a_falsification_verdict":True}
        lines.append(f"| {pid} | {len(subset)} | {len(overview[pid]['models'])} | {overview[pid]['seed_count']} | {note} |")
    (outdir/"scorecard.md").write_text("\n".join(lines)+"\n")
    (outdir/"evidence_manifest.json").write_text(json.dumps({
        "evidence_sha256":sha256(target),"measured_rows":len(df),
        "sources":sorted(df.source.unique().tolist()),"papers":overview,
        "warning":"All evidence must be verified against source/raw logs and official eligibility claims before publication"
    },indent=2)+"\n")
    print("Saved",len(df),"measured rows:",target)
    print("Scorecard:",outdir/"scorecard.md")

if __name__=="__main__":main()
