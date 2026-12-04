"""Verify the exact central claim from the OFFICIAL Hugging Face claim dataset."""
import json
from .registry import ROOT, ids

DATASET="Neurips-2026-MLIntern-Repro/papers"
CACHE=ROOT/"data"/"official_claims"
COLUMNS=["arxiv_id","title","track","difficulty","claim","claim_source",
         "metric","comparison","falsification_criterion","method","arxiv_url"]

def fetch(wanted=None,offline=False):
    wanted=list(wanted or ids())
    CACHE.mkdir(parents=True,exist_ok=True)
    found={}
    for pid in wanted:
        p=CACHE/(pid+".json")
        if p.exists():
            found[pid]=json.loads(p.read_text(encoding="utf-8"))
    if offline:
        return found
    from datasets import load_dataset, Image
    stream=load_dataset(DATASET,split="train",streaming=True)
    if getattr(stream,"features",None) and "image" in stream.features:
        stream=stream.cast_column("image",Image(decode=False))
    for row in stream:
        pid=str(row.get("arxiv_id","")).strip()
        if pid in wanted:
            record={k:row.get(k) for k in COLUMNS}
            record.update({"origin":DATASET,"status":"found_in_official_claim_list"})
            found[pid]=record
            (CACHE/(pid+".json")).write_text(json.dumps(record,indent=2,default=str)+"\n")
        if all(x in found for x in wanted):
            break
    return found

def report(wanted=None,offline=False):
    wanted=list(wanted or ids())
    results=fetch(wanted,offline=offline)
    return [{"arxiv_id":p,"eligibility":"verified" if p in results else
             ("not_in_cache" if offline else "NOT_FOUND"),
             "claim":results.get(p,{}).get("claim"),
             "falsification_criterion":results.get(p,{}).get("falsification_criterion")}
            for p in wanted]
