import importlib.util
import json
from pathlib import Path
import pytest
spec=importlib.util.spec_from_file_location('resume',Path(__file__).parents[1]/'scripts/resume_remasking_grid.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def fixture(tmp_path,monkeypatch):
 monkeypatch.setattr(m,'S',tmp_path)
 folder=tmp_path/'cell';folder.mkdir()
 raw=folder/'raw.jsonl';raw.write_text(json.dumps({'index':0,'steps':3,'is_correct':True,'full_response':'answer'})+'\n')
 (folder/'run.json').write_text(json.dumps({'returncode':0}))
 (folder/'condition.json').write_text(json.dumps({'files':{'cell/raw.jsonl':m.sha256(raw)}}))
 return folder,raw
def test_valid_completed_cell(tmp_path,monkeypatch):
 folder,raw=fixture(tmp_path,monkeypatch)
 assert m.verify(folder,{'num_samples':1})
def test_tampering_is_not_silently_rerun(tmp_path,monkeypatch):
 folder,raw=fixture(tmp_path,monkeypatch);raw.write_text('changed')
 with pytest.raises(AssertionError,match='Hash mismatch'):m.verify(folder,{'num_samples':1})
def test_incomplete_count_rejected(tmp_path,monkeypatch):
 folder,raw=fixture(tmp_path,monkeypatch)
 with pytest.raises(AssertionError):m.verify(folder,{'num_samples':2})
