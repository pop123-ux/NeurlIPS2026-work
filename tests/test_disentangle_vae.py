import importlib.util
import sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("dvae",root/"tasks"/"disentangle_vae.py")
mod=importlib.util.module_from_spec(spec);sys.modules["dvae"]=mod
spec.loader.exec_module(mod)

def test_full_fig6_beta_grid():
    plan=mod.plan("full")
    assert len(plan)==40
    assert len(set(plan))==40
    assert {round(x[1],3) for x in plan}=={0.001,0.01,0.1,1.0}
    assert {x[0] for x in plan}=={"diag","full"}
    assert {x[2] for x in plan}=={10,11,12,13,14}

def test_pilot_minimal():
    assert len(mod.plan("pilot"))==4
