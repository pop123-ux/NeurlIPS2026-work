"""Create an open benchmark DATASET folder from real evidence; no upload by default."""
import argparse
import json
from pathlib import Path
import pandas as pd
from research.registry import ROOT,load
from research.evidence import sha256

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence-csv",type=Path,required=True)
    p.add_argument("--paper-id",required=True)
    p.add_argument("--destination",type=Path)
    a=p.parse_args()
    papers={p["arxiv_id"]:p for p in load()["papers"]}
    if a.paper_id not in papers:p.error("Not in source spreadsheet")
    if not a.evidence_csv.is_file():p.error("Evidence CSV missing")
    df=pd.read_csv(a.evidence_csv)
    expected={"paper_id","model","seed","metric","value","protocol","source"}
    if not expected.issubset(df):p.error("Wrong input evidence schema")
    df=df[df.paper_id.astype(str)==a.paper_id]
    if df.empty:p.error("No measured values for the requested paper")
    folder=a.destination or ROOT/"outputs"/"datasets"/a.paper_id
    if folder.exists():raise FileExistsError(folder)
    folder.mkdir(parents=True)
    df.to_csv(folder/"evidence.csv",index=False)
    meta={"paper":a.paper_id,"measured_rows":len(df),
          "evidence_sha256":sha256(folder/"evidence.csv"),
          "source_sha256":sha256(a.evidence_csv),
          "results_status":"actual_experiment_import_only_not_an_independent_validation"}
    (folder/"provenance.json").write_text(json.dumps(meta,indent=2)+"\n")
    doc=("---\nlicense: mit\nlanguage:\n- en\ntask_categories:\n- tabular-regression\n"
         "pretty_name: NeurIPS Reproduction Evidence\n---\n\n"
         "# Actual reproduction evidence for "+a.paper_id+"\n\n"
         "Paper: https://arxiv.org/abs/"+a.paper_id+"\n\n"
         "This file aggregates only measured results from explicitly recorded runs. "
         "Check source/metric/protocol for each row and source manifests before drawing a scientific conclusion. "
         "In-sample fitting may not constitute generalization or paper-level falsification. "
         "The underlying author checkpoints and private data are not included.\n")
    (folder/"README.md").write_text(doc)
    print("Dataset staged for licensing and privacy review:",folder)
if __name__=="__main__":main()
