#!/usr/bin/env python3
"""Export a REAL existing local Codex session without starting another agent.

Codex CLI sessions are normally stored under ~/.codex/sessions/**/rollout-*.jsonl.
Nothing is uploaded; the raw session may include private messages and secrets.
This script copies one already-recorded session to runs/agents/ for manual review.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def codex_home():
    return Path(os.environ.get("CODEX_HOME") or Path.home()/".codex")

def session_files(base):
    if not base.exists():return []
    return sorted(base.rglob("rollout-*.jsonl"),key=lambda p:p.stat().st_mtime,reverse=True)

def session_matches_workspace(path,workspace):
    """Match actual session metadata, not random mentions in model messages."""
    wanted=str(workspace.resolve())
    try:
        with path.open(encoding="utf-8") as f:
            for n,line in enumerate(f):
                if n>15:break
                try:record=json.loads(line)
                except json.JSONDecodeError:continue
                if record.get("type")!="session_meta":continue
                cwd=record.get("payload",{}).get("cwd")
                return bool(cwd and Path(cwd).resolve()==workspace.resolve())
    except (OSError,ValueError):
        return False
    return False

def select_session(files,workspace,thread_id=None):
    if thread_id:
        candidates=[p for p in files if thread_id in p.name]
        if len(candidates)!=1:
            raise ValueError(f"Expected exactly one session with ID {thread_id}; found {len(candidates)}")
        return candidates[0]
    matches=[p for p in files if session_matches_workspace(p,workspace)]
    if not matches:
        raise FileNotFoundError(f"No recorded Codex CLI session metadata for workspace {workspace}. "
                                "Use --list to review candidates or --source with an exact session path.")
    return matches[0]

def jsonl_bytes(path):
    raw=Path(path).read_bytes()
    if not raw:raise ValueError("Selected session log is empty")
    lines=raw.splitlines(keepends=True)
    parsed=[]
    data=[]
    for line in lines:
        if not line.strip():continue
        try:
            event=json.loads(line)
        except (json.JSONDecodeError,UnicodeDecodeError):
            # A concurrently-written final record may be incomplete. Never invent or repair it.
            if line is lines[-1]:break
            raise ValueError("Malformed JSONL event: preserve original for investigation")
        parsed.append(event)
        data.append(line if line.endswith(b"\n") else line+b"\n")
    if not parsed:raise ValueError("No complete real Codex events in the session")
    return b"".join(data),len(parsed)

def export_session(source,output):
    output=Path(output)
    if output.exists():raise FileExistsError(f"Refusing overwrite: {output}")
    raw,count=jsonl_bytes(source)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_bytes(raw)
    digest=hashlib.sha256(raw).hexdigest()
    manifest={
       "source":str(Path(source).resolve()),
       "destination":str(output.resolve()),
       "recorded_event_count":count,
       "sha256":digest,
       "provenance":"preexisting Codex CLI session; no nested Codex process was created",
       "status":"PRIVATE_RAW_TRACE_REQUIRES_REDACTION_BEFORE_PUBLICATION",
    }
    output.with_suffix(".manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    return manifest

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,help="Exact existing rollout JSONL path")
    parser.add_argument("--thread-id",help="Codex thread ID, if multiple sessions share this workspace")
    parser.add_argument("--workspace",type=Path,default=ROOT)
    parser.add_argument("--output",type=Path,help="Destination in ignored runs/agents")
    parser.add_argument("--list",action="store_true",help="Only list session filenames; never print private contents")
    args=parser.parse_args()
    base=codex_home()/"sessions"
    matches=session_files(base)
    if args.list:
        for path in matches[:25]:
            print(("PROJECT" if session_matches_workspace(path,args.workspace) else "other"),
                  path,"bytes",path.stat().st_size)
        return
    selected=args.source or select_session(matches,args.workspace,args.thread_id)
    if not selected.is_file():parser.error("Session JSONL not found: "+str(selected))
    destination=args.output or ROOT/"runs"/"agents"/("codex_export_"+selected.stem+".jsonl")
    manifest=export_session(selected,destination)
    print("Copied genuine, PREEXISTING session:",manifest["destination"])
    print("Real JSONL events:",manifest["recorded_event_count"],"SHA256:",manifest["sha256"])
    print("WARNING: local, unredacted, PRIVATE transcript. Review/redact before any Hub upload.")
    print("NO codex exec or child agent was launched.")

if __name__=="__main__":main()
