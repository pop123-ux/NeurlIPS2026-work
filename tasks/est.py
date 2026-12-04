"""Run Junyi An's unmodified EST Table 5 benchmark supplied by the author.

Place the separately provided est_expressiveness.zip in inputs/ (ignored by git).
This task uses the actual author's benchmark_rotsym.py, NOT a stand-in model.
Reported accuracy is on the two training examples; there is no held-out test.
"""
import argparse
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path
from research.registry import ROOT
from research.evidence import run, freeze, sha256

def unpack_author_zip(archive, dest):
    archive=Path(archive).resolve()
    if not archive.is_file():
        raise FileNotFoundError(f"Author ZIP unavailable: {archive}")
    dest=Path(dest).resolve();dest.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        if not any(n.endswith("viz/benchmark_rotsym.py") for n in names):
            raise ValueError("This is not the author-provided EST Table 5 ZIP")
        for info in z.infolist():
            name=Path(info.filename)
            if name.is_absolute() or ".." in name.parts:
                raise ValueError(f"Unsafe archive member: {info.filename}")
            target=(dest/name).resolve()
            if not target.is_relative_to(dest):
                raise ValueError("ZIP path traversal")
        z.extractall(dest)
    roots=list(dest.glob("*/viz/benchmark_rotsym.py"))
    if len(roots)!=1:
        raise ValueError("Cannot determine unique author project root")
    return roots[0].parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",default=str(ROOT/"inputs"/"est_expressiveness.zip"))
    p.add_argument("--folds",nargs="+",type=int,default=[3,10,100])
    p.add_argument("--data-seeds",nargs="+",type=int,default=[0])
    p.add_argument("--runs",type=int,default=5)
    p.add_argument("--epochs",type=int,default=1500)
    p.add_argument("--lr",type=float,default=3e-4)
    p.add_argument("--gain",type=float,default=8192.)
    p.add_argument("--grid-samples",type=int,default=64)
    p.add_argument("--channels",type=int,default=32)
    p.add_argument("--operation",nargs="+",choices=["est","linear","pointwise"],default=["est"])
    p.add_argument("--device",default="cuda")
    p.add_argument("--with-tests",action="store_true")
    p.add_argument("--run-id",default="est_author_five_seed")
    p.add_argument("--execute",action="store_true",help="Required: training costs compute")
    a=p.parse_args()
    if any(n<2 for n in a.folds) or a.runs<1 or a.epochs<1:
        p.error("fold >= 2, runs >=1, epochs >=1")
    project=unpack_author_zip(a.archive,ROOT/"vendor"/"est_author")
    out=ROOT/"runs"/a.run_id
    if out.exists():raise FileExistsError(f"Refusing overwrite: {out}")
    out.mkdir(parents=True)
    jsonpath=(out/"raw_results.json").resolve()
    config={"author_archive_sha256":sha256(a.archive),
            "author_project_dir":str(project),"protocol":"same two training graphs; NO independent test set",
            "parameters":vars(a)}
    (out/"protocol.json").write_text(json.dumps(config,indent=2,default=str)+"\n")
    device=a.device
    args=[sys.executable,"-m","viz.benchmark_rotsym",
          "--device",device,"--folds",*map(str,a.folds),
          "--max-ell","1","--grid-samples",str(a.grid_samples),
          "--channels",str(a.channels),"--data-seeds",*map(str,a.data_seeds),
          "--operations",*a.operation,"--gains",str(a.gain),
          "--dtype","float64","--runs",str(a.runs),"--epochs",str(a.epochs),
          "--lr",str(a.lr),"--output",str(jsonpath)]
    if not a.execute:
        print("DRY RUN ONLY:"," ".join(args))
        print("Source:",project)
        shutil.rmtree(out)
        return
    freeze(out)
    if a.with_tests:
        run([sys.executable,"-m","unittest","discover","-s","tests","-v"],
            out/"numerical_tests",cwd=project)
    run(args,out/"benchmark",cwd=project)
    if not jsonpath.exists():
        raise RuntimeError("Author benchmark returned success without raw_results.json")
    results=json.loads(jsonpath.read_text())
    total=len(results.get("records",[]))
    expected=len(a.folds)*len(a.data_seeds)*len(a.operation)*a.runs
    if total!=expected:raise AssertionError(f"Expected {expected} runs, got {total}")
    print(f"Recorded {total} exact-author EST runs. Accuracy is IN-SAMPLE.")

if __name__=="__main__":
    main()
