import importlib.util
import sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("baseline",root/"tasks"/"est_baselines.py")
mod=importlib.util.module_from_spec(spec);sys.modules["baseline"]=mod
spec.loader.exec_module(mod)
def test_five_seed_baselines():
    plan=mod.plan([3,10,100],["tfn","mace"],[0,1,2,3,4],["original"])
    assert len(plan)==30
    assert len(set(plan))==30
def test_optional_readout_doubles():
    assert len(mod.plan([3],["tfn"],[0],["original","center"]))==2
