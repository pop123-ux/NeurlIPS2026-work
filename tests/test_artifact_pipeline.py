import importlib.util
import sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("pipeline",root/"scripts"/"artifact_pipeline.py")
module=importlib.util.module_from_spec(spec);sys.modules["pipeline"]=module
spec.loader.exec_module(module)

def test_privacy_scanner_catches_known_tokens():
    secret="hf_"+"A"*25
    assert any(p.search(secret) for p in module.PUBLIC_SENSITIVE)

def test_private_weights_disallowed():
    assert ".safetensors" in module.FORBIDDEN_SUFFIX
    assert ".zip" in module.FORBIDDEN_SUFFIX
    assert "agent_trace.jsonl" in module.NEEDED

def test_all_papers_stageable():
    assert len(module.PAPERS)==6
