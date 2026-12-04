import importlib.util
import sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("est_sweep",root/"tasks"/"est_sweep.py")
module=importlib.util.module_from_spec(spec);sys.modules["est_sweep"]=module
spec.loader.exec_module(module)

def test_full_ablation_plan_is_deduplicated_and_75_fits():
    plan=module.plan("full")
    assert len({tuple((j[k] for k in ("fold","data_seed","operation","grid_samples","gain","seed_start","seed_count","control"))) for j in plan})==len(plan)
    assert sum(j["seed_count"] for j in plan)==75

def test_pilot_small_scale():
    jobs=module.plan("pilot")
    assert all(j["seed_count"]==1 for j in jobs)
    assert len(jobs)<20

def test_phases_unique_where_possible():
    for fold in (3,10,100):
        phases=module.phase_seeds(fold,5)
        assert len(phases)==5
        assert len({p["k"] for p in phases})==min(fold,5)
