"""Export measured JSON and reviewed text logs; never export source or checkpoints."""
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "evidence" / "est_table5_20261209" / "raw"


def export(archive, prefix, names):
    with zipfile.ZipFile(ROOT / "outputs" / archive) as z:
        if z.testzip() is not None:
            raise ValueError(f"CRC failure: {archive}")
        for member in names(z.namelist()):
            source = Path(member)
            if source.is_absolute() or ".." in source.parts:
                raise ValueError(member)
            target = DEST / prefix / source
            if target.suffix == ".log":
                target = target.with_suffix(".txt")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(member))


def est(names):
    allowed = {"raw_results.json", "protocol.json", "pip_freeze.txt",
               "benchmark/run.json", "benchmark/full.log",
               "numerical_tests/run.json", "numerical_tests/full.log"}
    return [n for n in names if n in allowed]


def controls(names):
    return [n for n in names if n.endswith(("/metrics.json", "/protocol.json",
            "/launch_manifest.json", "/modal_driver.log", "/pip_freeze.txt"))]


if __name__ == "__main__":
    export("est_modal_5seed_results.zip", "est", est)
    export("est_modal_controls_smoke.zip", "pilot", controls)
    export("est_modal_controls_5seed.zip", "baselines", controls)
