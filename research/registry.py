"""Exact source-sheet snapshot; 7 entries = 6 papers, five submissions maximum."""
import json
import re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "catalog" / "papers.json"
ARXIV = re.compile(r"^\d{4}\.\d{5}$")

def load():
    obj=json.loads(CATALOG.read_text(encoding="utf-8"))
    ids=[p["arxiv_id"] for p in obj["papers"]]
    if len(set(ids))!=len(ids) or any(not ARXIV.fullmatch(pid) for pid in ids):
        raise ValueError("Invalid or duplicated canonical arXiv IDs")
    if sum(len(p["rows"]) for p in obj["papers"])!=obj["source_rows_total"]:
        raise ValueError("Spreadsheet-source row count mismatch")
    return obj

def ids():
    return [p["arxiv_id"] for p in load()["papers"]]

def select(papers):
    chosen=list(dict.fromkeys(papers))
    if any(p not in ids() for p in chosen):
        raise ValueError("Unknown ID: not in source sheet snapshot")
    if len(chosen)>load()["maximum_submitted_papers"]:
        raise ValueError("At most five distinct papers may be submitted")
    return chosen
