import importlib.util
import sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("nbdiff_eval",root/"scripts"/"evaluate_nbdiff.py")
mod=importlib.util.module_from_spec(spec);sys.modules["nbdiff_eval"]=mod
spec.loader.exec_module(mod)

def test_final_numeric_answer():
    assert mod.last_number("The answer is 2,400.5") == 2400.5
    assert mod.last_number("reasoning 10 and #### 42") == 42
    assert mod.last_number("no numbers here") is None
