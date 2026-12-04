import importlib.util
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("campaign",ROOT/"scripts"/"campaign.py")
mod=importlib.util.module_from_spec(spec)
import sys
sys.modules["campaign"]=mod
spec.loader.exec_module(mod)

def test_plans_cover_all_six():
    for profile in ["pilot","full"]:
        jobs=mod.make_jobs(profile)
        assert len(jobs)==len({j.id() for j in jobs})
        assert set(mod.SOURCE_IDS[j.task] for j in jobs)=={
          "2505.23086","2606.12232","2512.06776",
          "2601.22947","2605.01217","2410.22559"
        }
        assert all(j.output and j.command for j in jobs)

def test_gpu_jobs_require_permission_where_appropriate():
    jobs=mod.make_jobs("pilot")
    assert any(j.task=="nbdiff" and j.permission=="N2026_TRUST_REMOTE_CODE" for j in jobs)
    assert any(j.task=="arfp" and "ARFP_THRESHOLD" in j.permission for j in jobs)

def test_five_seed_full_remasking():
    jobs=mod.make_jobs("full")
    args=next(j.command for j in jobs if j.task=="remasking")
    for seed in range(10,15):assert str(seed) in args
    assert "--execute" in args

def test_pilot_small_scale():
    jobs=mod.make_jobs("pilot")
    cmd=next(j.command for j in jobs if j.task=="remasking")
    assert "--num-samples" in cmd and "16" in cmd

def test_no_silent_publishing():
    for profile in ["pilot","full"]:
        for job in mod.make_jobs(profile):
            assert not any("upload" in x or "publish" in x for x in job.command)
