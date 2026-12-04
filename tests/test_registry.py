import pytest
from research.registry import load,ids,select

def test_sheet_is_seven_rows_six_papers():
    r=load()
    assert len(r["papers"])==6
    assert sum(len(p["rows"]) for p in r["papers"])==7

def test_invalid_selections_rejected():
    with pytest.raises(ValueError):select(ids())
    assert len(select(ids()[:5]))==5

def test_malformed_sheet_link_preserved():
    p=next(x for x in load()["papers"] if x["arxiv_id"]=="2606.12232")
    assert p["original_sheet_id"]=="2606.1223"
