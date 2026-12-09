"""No-GPU tests for the evidence verifier and archive packer."""
import hashlib
import importlib.util
import json
import tarfile
from pathlib import Path

MODULE = Path(__file__).resolve().parents[1] / "scripts/research_handoff.py"
spec = importlib.util.spec_from_file_location("handoff", MODULE)
handoff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(handoff)


def test_verifier_refuses_to_promote_missing_or_corrupted_raw(tmp_path):
    base = tmp_path / "runs/campaign_remasking_gsm8k_sweep64_seed10"
    base.mkdir(parents=True)
    protocol = {"seeds": [10], "block_lengths": [32], "unmasking_thresholds": [0.5],
                "methods": ["wino"], "num_samples": 2}
    (base / "protocol.json").write_text(json.dumps(protocol))
    label = "llada_gsm8k_wino_block32_seed10_threshold0.5"
    folder = base / label
    folder.mkdir()
    raw = b"".join(json.dumps({"index": i, "is_correct": bool(i), "steps": i + 1,
                               "full_response": "test"}).encode() + b"\n" for i in range(2))
    rel = f"{label}/upstream_results/results.jsonl"
    condition = {"seed": 10, "block_length": 32, "unmasking_threshold": 0.5,
                 "method": "wino", "files": {rel: hashlib.sha256(raw).hexdigest()}}
    (base / "summary.json").write_text(json.dumps({"conditions": [condition]}))
    (folder / "condition.json").write_text(json.dumps(condition))
    (folder / "run.json").write_text(json.dumps({"returncode": 0}))
    report = handoff.check_evidence(tmp_path)
    assert report["grid"]["status"] == "INCOMPLETE"
    assert report["grid"]["independently_verified_raw_conditions"] == 0
    file = base / rel
    file.parent.mkdir(parents=True)
    file.write_bytes(raw)
    report = handoff.check_evidence(tmp_path)
    assert report["grid"]["status"] == "VERIFIED"
    assert report["grid"]["independently_verified_raw_conditions"] == 1
    file.write_bytes(raw + b"bad")
    report = handoff.check_evidence(tmp_path)
    assert report["grid"]["status"] == "INCOMPLETE"
    assert any("SHA256 mismatch" in e for e in report["errors"])


def test_review_archive_preserves_nested_dot_cache_raw_files(tmp_path):
    root = tmp_path / "repo"
    file = root / "runs/experiment/.cache/models/raw.jsonl"
    file.parent.mkdir(parents=True)
    file.write_text('{"index": 0}\n')
    private = root / "runs/agents/private-session.jsonl"
    private.parent.mkdir(parents=True)
    private.write_text("private")
    dest = tmp_path / "review.tar.gz"
    result = handoff.pack(root, dest)
    assert result["included_files"] == 1
    with tarfile.open(dest, "r:gz") as archive:
        names = archive.getnames()
        manifest = json.load(archive.extractfile("repo/HANDOFF_SHA256_MANIFEST.json"))
        contents = archive.extractfile("repo/runs/experiment/.cache/models/raw.jsonl").read()
    assert "repo/runs/agents/private-session.jsonl" not in names
    assert hashlib.sha256(contents).hexdigest() == manifest["sha256_by_relative_path"]["runs/experiment/.cache/models/raw.jsonl"]
