"""Actual Modal GPU execution of the author-provided EST experiment.

Before use:
  pip install modal
  modal setup
  modal volume create neurips-est-private-inputs
  modal volume put neurips-est-private-inputs inputs/est_expressiveness.zip /est_expressiveness.zip
  modal run tasks/modal_est.py

The author archive is PRIVATE input; do not make a public dataset of it without
permission. Modal Volume output must be downloaded and uploaded to HF only after
reviewing private contents and publishing agent trace and environment.
"""
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
import modal

app=modal.App("neurips-est-table5-reproduction")
image=(
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.4.0","torch-geometric==2.6.1","e3nn==0.5.7",
        "numpy==1.26.4","scipy==1.16.1","sympy==1.13.1",
        "opt-einsum==3.4.0","opt-einsum-fx==0.1.4",
        "scikit-learn==1.7.1","tqdm==4.66.4","pandas>=2.2,<3"
    )
    # Image build directives must precede add_local_dir mounts (Modal SDK requirement).
    .workdir("/root/work")
    .add_local_dir("research","/root/work/research")
    .add_local_dir("tasks","/root/work/tasks")
    .add_local_dir("catalog","/root/work/catalog")
)
inputs=modal.Volume.from_name("neurips-est-private-inputs",create_if_missing=True)
outputs=modal.Volume.from_name("neurips-est-repro-output",create_if_missing=True)

@app.function(image=image,gpu="L4",timeout=7200,volumes={"/mnt/private":inputs,"/mnt/outputs":outputs})
def reproduce():
    archive=Path("/mnt/private/est_expressiveness.zip")
    if not archive.is_file():
        raise FileNotFoundError("Upload author ZIP into neurips-est-private-inputs first")
    env=os.environ.copy()
    env["PYTHONPATH"]="/root/work"
    env["OMP_NUM_THREADS"]="1"
    command=[sys.executable,"tasks/est.py","--archive",str(archive),
             "--folds","3","10","100","--runs","5","--epochs","1500",
             "--lr","0.0003","--gain","8192","--grid-samples","64",
             "--channels","32","--device","cuda","--with-tests",
             "--run-id","est_modal_5seed","--execute"]
    subprocess.run(command,check=True,env=env,cwd="/root/work")
    run_dir=Path("/root/work/runs/est_modal_5seed")
    bundle=Path("/mnt/outputs/est_modal_5seed_results.zip")
    with zipfile.ZipFile(bundle,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(run_dir.rglob("*")):
            if path.is_file():z.write(path,path.relative_to(run_dir))
    outputs.commit()
    return {"platform":"Modal","result_volume":"neurips-est-repro-output",
            "result_path":bundle.name,
            "study":"exact-author two-example in-sample EST fit; 5 seeds; n=3/10/100",
            "note":"Not yet submitted or published to HF"}

@app.local_entrypoint()
def main():
    print(json.dumps(reproduce.remote(),indent=2))
