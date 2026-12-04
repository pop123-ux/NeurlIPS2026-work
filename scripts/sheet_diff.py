"""Compare downloaded CSV export of original Google Sheet with catalog snapshot.

The sheet may be private. Download CSV manually from Google Sheets; don't
pretend an anonymous web request can read private data. This script never edits
the sheet nor guesses missing arXiv digits.
"""
import argparse
import csv
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse
from research.registry import load

ID=re.compile(r"\b\d{4}\.\d{4,5}\b")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv",type=Path,required=True)
    a=p.parse_args()
    if not a.csv.is_file():p.error("Missing exported Sheet CSV")
    with a.csv.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.reader(f))
    found=Counter()
    for row in rows[1:]:
        if not row or not row[0].strip():continue
        match=ID.search(row[0])
        if match:found[match.group(0)]+=1
    registry=load()
    canonical={p["arxiv_id"] for p in registry["papers"]}
    raw={}
    for p in registry["papers"]:
        raw_id=p.get("original_sheet_id",p["arxiv_id"])
        raw[raw_id]=raw.get(raw_id,0)+len(p["rows"])
    print("Sheet extracted IDs:",dict(found))
    print("Snapshot expected raw IDs:",raw)
    print("NEW rows needing research:",sorted(set(found)-set(raw)))
    print("REMOVED raw IDs:",sorted(set(raw)-set(found)))
    for k in set(found)&set(raw):
        if found[k]!=raw[k]:
            print("COUNT CHANGED:",k,found[k],"vs",raw[k])
    print("No files or Google Sheets were mutated.")

if __name__=="__main__":main()
