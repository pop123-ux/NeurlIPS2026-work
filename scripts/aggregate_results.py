"""Turn actual EST author JSON and/or baseline CSV into a Space evidence CSV.

No unseen outcome is imputed; no fake rows are produced.
"""
import argparse
import csv
import json
from pathlib import Path
import pandas as pd

def author_json(path):
    doc=json.loads(Path(path).read_text())
    out=[]
    for rec in doc.get("records",[]):
        final=rec.get("final",{})
        if "accuracy_pct" not in final:continue
        fold=rec.get("fold")
        model=rec.get("operation","est").upper()
        out.append({"paper_id":"2505.23086","model":model,
          "seed":rec.get("seed"),"metric":"train_accuracy_pct","value":final["accuracy_pct"],
          "protocol":f"author benchmark; n={fold}; in-sample two-graph classification",
          "source":str(Path(path).resolve())})
        if "minimum_logit_margin" in final:
            out.append({"paper_id":"2505.23086","model":model,"seed":rec.get("seed"),
               "metric":"minimum_logit_margin","value":final["minimum_logit_margin"],
               "protocol":f"author benchmark; n={fold}","source":str(Path(path).resolve())})
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--author-json",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if not a.author_json.is_file():p.error("Input JSON doesn't exist")
    rows=author_json(a.author_json)
    if not rows:raise ValueError("No compatible, actually measured rows in source JSON")
    a.output.parent.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows).to_csv(a.output,index=False)
    print(f"Saved {len(rows)} real evidence observations to {a.output}")

if __name__=="__main__":main()
