"""CPU-only tests for scheduling, provenance and basic research controls."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("remasking_repro", ROOT / "scripts/remasking_repro.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

SHA = "a" * 40


def test_pilot_is_four_official_matched_conditions():
    rows = m.build_cells("pilot")
    assert len(rows) == 4
    assert {r["block"] for r in rows} == {32, 128}
    assert {r["method"] for r in rows} == {"fastdllm", "wino"}
    assert {r["seed"] for r in rows} == {10}
    assert {r["threshold"] for r in rows} == {0.6}


def test_five_seed_study_is_sixty_conditions():
    rows = m.build_cells("five-seed")
    assert len(rows) == 60
    assert {r["seed"] for r in rows} == {10, 11, 12, 13, 14}
    assert len({m.cell_id(r) for r in rows}) == 60


def test_saber_and_cover_not_given_wino_thresholds():
    rows = m.build_cells("five-seed", methods=("saber", "cover"))
    assert len(rows) == 20
    assert all(r["threshold"] is None for r in rows)


def test_duplicate_methods_rejected():
    with pytest.raises(ValueError):
        m.build_cells("pilot", methods=("wino", "wino"))


def test_records_validate_indices_and_nfe(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text('\n'.join([
        json.dumps({"index": i, "steps": i + 1, "full_response": "test", "is_correct": i == 0})
        for i in range(2)]) + "\n")
    rows = m.load_records(p, 2)
    assert rows[0]["steps"] == 1
    with pytest.raises(ValueError):
        m.load_records(p, 3)


def test_bad_nfe_rejected(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text(json.dumps({"index": 0, "steps": 0, "full_response": "x", "is_correct": True}))
    with pytest.raises(ValueError):
        m.load_records(p, 1)


def completed_fixture(tmp_path):
    row = m.build_cells("pilot")[0]
    spec = {"source_commit": SHA, "first_n_samples": 1}
    folder = tmp_path / m.cell_id(row)
    folder.mkdir()
    content = [{"index": 0, "steps": 8, "full_response": "response", "is_correct": False}]
    (folder / "results.jsonl").write_text(json.dumps(content[0]) + "\n")
    (folder / "effective_config.yaml").write_text("config_name: reproducible\n")
    (folder / "full.log").write_text("Actual upstream output\n")
    (folder / "run.json").write_text(json.dumps({"returncode": 0}) + "\n")
    m.write_json(folder / "condition.json", {
        "cell": row, "source_commit": SHA, "samples": 1,
        "sha256": {name: m.sha256(folder / name) for name in
                   ("results.jsonl", "effective_config.yaml", "full.log", "run.json")}
    })
    return folder, row, spec


def test_completed_data_auditable_and_tampering_is_rejected(tmp_path):
    folder, row, spec = completed_fixture(tmp_path)
    assert m.read_completed(folder, row, spec)[1][0]["steps"] == 8
    (folder / "results.jsonl").write_text("tampered")
    with pytest.raises(ValueError, match="tampered"):
        m.read_completed(folder, row, spec)


def test_partial_run_never_overwritten(tmp_path):
    folder, row, spec = completed_fixture(tmp_path)
    (folder / "condition.json").unlink()
    with pytest.raises(RuntimeError, match="Unfinished"):
        m.read_completed(folder, row, spec)


def test_paired_contrast_recovers_matched_delta():
    base = {"model": "llada", "seed": 10, "block": 32, "threshold": 0.6}
    fast = [dict(index=0, is_correct=False, steps=4), dict(index=1, is_correct=True, steps=4)]
    wino = [dict(index=0, is_correct=True, steps=7), dict(index=1, is_correct=True, steps=5)]
    conditions, pairs = m.aggregate([(dict(base, method="fastdllm"), fast),
                                     (dict(base, method="wino"), wino)], {})
    assert len(conditions) == 2
    assert len(pairs) == 1
    assert pairs[0]["wino_only"] == 1
    assert pairs[0]["accuracy_delta_pp"] == 50
    assert pairs[0]["extra_nfe_per_question"] == 2.0


def test_default_cli_run_is_dry_and_has_no_gpu_requirements():
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts/remasking_repro.py"), "run",
         "--model-revision", SHA, "--samples", "8"],
        capture_output=True, text=True, timeout=15
    )
    assert r.returncode == 0, r.stderr
    assert "DRY RUN ONLY" in r.stdout
