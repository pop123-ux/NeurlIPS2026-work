"""RunPod CLI. Research all six paper candidates; submit at most five."""
import argparse
import json
import subprocess
import sys
from .registry import ROOT,load,select
from .claims import report
from .evidence import archive_run

RUNNERS={"est":"tasks/est.py","remasking":"tasks/remasking.py",
         "nbdiff":"tasks/nbdiff.py","ctc":"tasks/ctc.py",
         "arfp":"tasks/arfp.py","disentangle":"tasks/disentangle.py"}

def main(argv=None):
    p=argparse.ArgumentParser(description="NeurIPS 2026 experiment workspace")
    sub=p.add_subparsers(dest="cmd",required=True)
    sub.add_parser("catalog")
    q=sub.add_parser("claims");q.add_argument("--offline",action="store_true");q.add_argument("ids",nargs="*")
    q=sub.add_parser("select");q.add_argument("ids",nargs="+")
    q=sub.add_parser("run");q.add_argument("paper",choices=RUNNERS);q.add_argument("--execute",action="store_true");q.add_argument("passthrough",nargs=argparse.REMAINDER)
    q=sub.add_parser("pack");q.add_argument("run_dir");q.add_argument("output")
    a=p.parse_args(argv)
    if a.cmd=="catalog":
        obj=load()
        for row in obj["papers"]:
            print(row["arxiv_id"],row["title"],"rows",row["rows"],"tracks",row["priorities"])
        print("Unique:",len(obj["papers"]),"Source rows:",obj["source_rows_total"])
    elif a.cmd=="claims": print(json.dumps(report(a.ids or None,offline=a.offline),indent=2,default=str))
    elif a.cmd=="select":print(json.dumps({"selected":select(a.ids),"submitted":False},indent=2))
    elif a.cmd=="run":
        flags=a.passthrough[1:] if a.passthrough[:1]==["--"] else a.passthrough
        cmd=[sys.executable,str(ROOT/RUNNERS[a.paper]),*flags]
        print("COMMAND:",*cmd,flush=True)
        if a.execute:raise SystemExit(subprocess.call(cmd,cwd=ROOT))
    elif a.cmd=="pack":print(archive_run(a.run_dir,a.output))

if __name__=="__main__":main()
