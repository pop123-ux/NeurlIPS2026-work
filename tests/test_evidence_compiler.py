import importlib.util
import sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("compiler",root/"scripts"/"compile_evidence.py")
mod=importlib.util.module_from_spec(spec);sys.modules["compiler"]=mod
spec.loader.exec_module(mod)

def test_invalid_values_not_included():
    data=[]
    mod.add(data,"2505.23086","EST",0,"acc",float("nan"),"fit","s")
    mod.add(data,"2505.23086","EST",0,"acc",float("inf"),"fit","s")
    assert data==[]
    mod.add(data,"2505.23086","EST",0,"acc",100,"fit","s")
    assert data[0]["value"]==100

def test_all_papers_have_catalog_entries():
    assert len(mod.PAPERS)==6
