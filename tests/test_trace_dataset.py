import importlib.util
import sys
import pytest
from pathlib import Path

root=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("trace_dataset",root/"scripts"/"trace_dataset.py")
m=importlib.util.module_from_spec(spec);sys.modules["trace_dataset"]=m
spec.loader.exec_module(m)

def test_real_jsonl_validator():
    assert m.verify_text('{"type":"session","id":1}\n')==1
    with pytest.raises(ValueError):m.verify_text('')
    with pytest.raises(ValueError):m.verify_text('{"type":"invalid"')
    with pytest.raises(ValueError):
        m.verify_text('{"access_token":"hf_'+'a'*26+'"}\n')
