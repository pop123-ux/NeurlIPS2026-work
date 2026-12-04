from pathlib import Path
import importlib.util
import json
import sys
import pytest

root=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("export_codex",root/"scripts"/"codex_export_session.py")
mod=importlib.util.module_from_spec(spec);sys.modules["export_codex"]=mod
spec.loader.exec_module(mod)

def mock_rollout(tmp_path,cwd):
    path=tmp_path/"rollout-2026-12-04T16-00-00-123.jsonl"
    content=[
        {"type":"session_meta","payload":{"cwd":str(cwd),"id":"123"}},
        {"type":"event_msg","payload":{"type":"user_message","message":"Run tests"}},
    ]
    path.write_text("".join(json.dumps(x)+"\n" for x in content))
    return path

def test_select_existing_project_session(tmp_path):
    source=mock_rollout(tmp_path,root)
    assert mod.select_session([source],root)==source
    assert mod.session_matches_workspace(source,root)

def test_export_existing_real_events(tmp_path):
    source=mock_rollout(tmp_path,root)
    out=tmp_path/"output"/"export.jsonl"
    manifest=mod.export_session(source,out)
    assert out.read_bytes()==source.read_bytes()
    assert manifest["recorded_event_count"]==2
    assert manifest["provenance"].startswith("preexisting")
    assert out.with_suffix(".manifest.json").exists()
    with pytest.raises(FileExistsError):mod.export_session(source,out)

def test_fails_if_missing_project_metadata(tmp_path):
    path=mock_rollout(tmp_path,root)
    with pytest.raises(FileNotFoundError):mod.select_session([path],tmp_path)
