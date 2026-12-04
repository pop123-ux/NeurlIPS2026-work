"""Package public-safe Space source and explicitly measured evidence (no upload)."""
import argparse
import json
import shutil
from pathlib import Path
import pandas as pd
from research.registry import ROOT,load

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paper-id",required=True)
    p.add_argument("--evidence-csv",type=Path,required=True)
    p.add_argument("--destination",type=Path,default=None)
    a=p.parse_args()
    paper=next((x for x in load()["papers"] if x["arxiv_id"]==a.paper_id),None)
    if paper is None:p.error("Paper missing from catalog")
    if not a.evidence_csv.is_file():p.error("Measured CSV not found")
    df=pd.read_csv(a.evidence_csv)
    expected={"paper_id","model","seed","metric","value","protocol","source"}
    if not expected.issubset(set(df.columns)):
        p.error(f"Evidence CSV must contain columns {sorted(expected)}")
    df=df[df.paper_id.astype(str)==a.paper_id]
    if df.empty:p.error("No measured rows for selected paper; refusing empty or fake Space")
    dest=a.destination or ROOT/"outputs"/"spaces"/a.paper_id
    if dest.exists():raise FileExistsError(f"Destination exists: {dest}")
    dest.mkdir(parents=True)
    base=ROOT/"spaces"/"evidence_explorer"
    shutil.copy(base/"app.py",dest/"app.py")
    shutil.copy(base/"requirements.txt",dest/"requirements.txt")
    df.to_csv(dest/"evidence.csv",index=False)
    metadata={"paper_id":a.paper_id,"title":paper["title"],"original_arxiv_url":f"https://arxiv.org/abs/{a.paper_id}",
      "results_status":"imported_measured_csv_not_independent_verification",
      "note":"Review PII/secrets/licenses before publishing; attach full run logs and agent trace."}
    (dest/"metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    header="---\ntitle: NeurIPS Evidence Explorer\nemoji: 🔬\ncolorFrom: blue\ncolorTo: purple\nsdk: gradio\napp_file: app.py\npinned: false\n---\n"
    body=f"\n# {paper['title']}\n\nRead the measurement sources carefully. This Space is a VIEW, not a claim of falsification.\n\nRequired for submission: raw code, environment, actual and published values, full logs, verdict, and agent trace in a Hub dataset.\n"
    (dest/"README.md").write_text(header+body)
    print("Space staged for review:",dest)

if __name__=="__main__":main()
