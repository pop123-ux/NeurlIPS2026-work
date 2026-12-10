"""CPU-only statistical checks. Synthetic arrays here test math, NOT experiment claims."""
import importlib.util
import math
from pathlib import Path

import pytest

MODULE = Path(__file__).parents[1] / "scripts/remasking_statistics.py"
spec = importlib.util.spec_from_file_location("remasking_statistics", MODULE)
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)


def test_wilson_interval_extremes():
    lo, hi = stats.wilson_95(0, 64)
    assert lo == pytest.approx(0, abs=1e-14)
    assert 0 < hi < 0.1
    lo, hi = stats.wilson_95(64, 64)
    assert lo > 0.9 and hi == pytest.approx(1, abs=1e-14)


def test_nested_bootstrap_is_deterministic_and_paired():
    pairs = {10: [(1, 2)] * 4, 11: [(1, 2)] * 4}
    a = stats.nested_pair_bootstrap(pairs, repetitions=300, seed=111)
    b = stats.nested_pair_bootstrap(pairs, repetitions=300, seed=111)
    assert a == b
    assert a["delta_accuracy_ci_low_pp"] == 100
    assert a["delta_accuracy_ci_high_pp"] == 100
    assert a["extra_nfe_ci_low"] == 2


def test_nested_bootstrap_rejects_empty():
    with pytest.raises(ValueError):
        stats.nested_pair_bootstrap({}, repetitions=200)


def test_quantile_interpolation():
    assert stats.quantile([0, 2, 4], 0.25) == 1
