#!/usr/bin/env python3
"""Provenance-first reproduction of remasking-dLLM (arXiv:2606.12232).

CPU-only: plan, audit, report. GPU-only: run --execute.
Uses the authors' actual src/eval.py and exact YAML configurations.
No implicit downloads, simulated generations, overwrite or paid GPU startup.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import itertools
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = "https://github.com/stipefrkovic/remasking-dllm"
# Pinned, previously restored upstream checkout. Change only with a documented protocol amendment.
SOURCE_COMMIT = "6a646da4a1c1a8b4fe93289dc075ebcd3e6dd160"
DATASET_REVISION = "740312add88f781978c0658806c59bc2815b9866"
METHODS = ("fastdllm", "wino", "saber", "cover")
RESULT_PATTERN = re.compile(r"Results saved to\\s+([^\\r\\n]+\\.jsonl)")
HEX40 = re.compile(r"^[0-9a-f]{40}$")


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for buf in iter(lambda: f.read(1024 * 1024), b""):
            h.update(buf)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def safe_id(text):
    return re.sub(r"[^a-z0-9_-]+", "_", str(text).lower()).strip("_")


def cell_id(row):
    t = "default" if row["threshold"] is None else str(row["threshold"]).replace(".", "p")
    return f"{row['model']}_{row['benchmark']}_{row['method']}_b{row['block']}_t{t}_s{row['seed']}"


def build_cells(phase="pilot", model="llada", benchmark="gsm8k", methods=("fastdllm", "wino")):
    """Methods Saber/COVER do not share WINO's threshold; don't manufacture a threshold grid."""
    if model not in ("llada", "dream") or benchmark != "gsm8k":
        raise ValueError("Current claim-exact runner supports llada/dream and gsm8k only")
    if phase not in ("pilot", "five-seed"):
        raise ValueError(phase)
    if not methods or any(m not in METHODS for m in methods) or len(set(methods)) != len(methods):
        raise ValueError(f"Unknown or duplicate method: {methods}")
    seeds = (10,) if phase == "pilot" else (10, 11, 12, 13, 14)
    blocks = (32, 128)
    thresholds = (0.6,) if phase == "pilot" else (0.5, 0.6, 0.7)
    rows = []
    for seed, block, method in itertools.product(seeds, blocks, methods):
        for threshold in (thresholds if method in ("fastdllm", "wino") else (None,)):
            rows.append(dict(model=model, benchmark=benchmark, seed=seed, block=block,
                             method=method, threshold=threshold))
    return rows


def protocol(args):
    if not HEX40.fullmatch(args.source_commit) or not HEX40.fullmatch(args.model_revision) or not HEX40.fullmatch(args.dataset_revision):
        raise ValueError("Exact 40-character source/model/dataset revisions are required")
    if args.samples < 1 or args.samples > 1319:
        raise ValueError("GSM8K has 1,319 test questions; --samples must be 1..1319")
    methods = tuple(args.methods)
    cells = build_cells(args.phase, args.model, "gsm8k", methods)
    return dict(paper="2606.12232", upstream=UPSTREAM, source_commit=args.source_commit,
                model_repo=("GSAI-ML/LLaDA-8B-Instruct" if args.model == "llada" else "Dream-org/Dream-v0-Instruct-7B"),
                model_revision=args.model_revision, dataset_repo="openai/gsm8k",
                dataset_revision=args.dataset_revision, benchmark="gsm8k", split="test",
                first_n_samples=args.samples, phase=args.phase, methods=methods, model=args.model,
                block_lengths=[32, 128], seeds=sorted(set(r["seed"] for r in cells)),
                thresholds=[0.6] if args.phase == "pilot" else [0.5, 0.6, 0.7],
                generation_temperature=0.0, backend="official src/eval.py", cells=cells,
                note="First N questions only when N<1319; multiple inference RNG seeds, not new model weights. "
                     "Compare measured NFE; do not pool wall times across hardware.")


def git_output(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True, stderr=subprocess.PIPE).strip()


def preflight(args, spec):
    vendor = Path(args.vendor).resolve()
    if not (vendor / "src/eval.py").is_file():
        raise FileNotFoundError(f"Official upstream checkout missing: {vendor}/src/eval.py")
    actual_commit = git_output(vendor, "rev-parse", "HEAD")
    if actual_commit != spec["source_commit"]:
        raise RuntimeError(f"Upstream commit mismatch: {actual_commit} != {spec['source_commit']}")
    if git_output(vendor, "status", "--porcelain"):
        raise RuntimeError("The authors' vendor source is dirty; refuse untracked modifications")
    model_path = Path(args.model_snapshot).resolve()
    dataset_path = Path(args.dataset_snapshot).resolve()
    if not model_path.is_dir() or not dataset_path.is_dir():
        raise FileNotFoundError("Pinned model and dataset snapshots must already be downloaded")
    if model_path.name != spec["model_revision"] or dataset_path.name != spec["dataset_revision"]:
        raise ValueError("Snapshot paths must end in their exact pinned 40-char revision names")
    if not list(model_path.glob("*.safetensors")):
        raise RuntimeError("No safetensors model weights in the pinned local model snapshot")
    gold = list((dataset_path / "main").glob("test-*.parquet"))
    if len(gold) != 1:
        raise RuntimeError("Expected one pinned GSM8K main/test parquet file; got " + str(gold))
    for method in spec["methods"]:
        conf = vendor / "configs" / spec["model"] / "gsm8k" / (method + ".yaml")
        if not conf.is_file():
            raise FileNotFoundError(conf)
    return vendor, model_path, dataset_path, gold[0]


def load_gold(parquet_path, vendor):
    try:
        import pyarrow.parquet as pq
    except ImportError as e:
        raise RuntimeError("pip install pyarrow to verify GSM8K labels against the pinned gold data") from e
    spec = importlib.util.spec_from_file_location("official_gsm8k", vendor / "src/dataset_utils/gsm8k.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = pq.read_table(parquet_path).to_pylist()
    return rows, module


def load_records(path, n, gold=None):
    records = [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]
    if len(records) != n or [r.get("index") for r in records] != list(range(n)):
        raise ValueError(f"Missing, re-ordered or repeated sample indices: {path}")
    for i, row in enumerate(records):
        if not isinstance(row.get("is_correct"), bool) or not isinstance(row.get("steps"), int) or row["steps"] < 1:
            raise ValueError(f"Invalid correctness / NFE at {path}, index {i}")
        if not isinstance(row.get("full_response"), str):
            raise ValueError(f"Response is not text at index {i}")
        if gold is not None:
            data, official = gold
            if len(data) < n:
                raise ValueError("Gold dataset shorter than expected")
            predicted = official.gsm8k_extract_answer(row["full_response"])
            expected_correct = official.gsm8k_is_correct(predicted, data[i]["answer"])
            if row.get("prediction") != predicted or row["is_correct"] != expected_correct:
                raise ValueError(f"Prediction/gold label mismatch at sample {i}")
    return records


def effective_yaml(vendor, row, args, destination):
    try:
        import yaml
    except ImportError as e:
        raise RuntimeError("pip install pyyaml to prepare the original YAML config") from e
    template = vendor / "configs" / row["model"] / "gsm8k" / (row["method"] + ".yaml")
    cfg = yaml.safe_load(template.read_text(encoding="utf-8"))
    cfg["model_path"] = str(Path(args.model_snapshot).resolve())
    cfg["dataset_config"]["load_dataset_args"]["path"] = str(Path(args.dataset_snapshot).resolve())
    cfg["num_samples"] = args.samples
    cfg["generation_args"]["block_length"] = row["block"]
    if cfg["generation_args"]["temperature"] != 0.0:
        raise ValueError("Expected paper greedy GSM8K protocol; do not silently change temperature")
    if row["method"] in ("fastdllm", "wino"):
        if cfg["method"] != "wino":
            raise ValueError("Authors implement Fast-dLLM/WINO as wino decoding; config differs")
        expected_back = 0.0 if row["method"] == "fastdllm" else 0.8
        if cfg["method_args"]["wino"]["threshold_back"] != expected_back:
            raise ValueError(f"{row['method']} back-threshold is not the expected {expected_back}")
        cfg["method_args"]["wino"]["threshold"] = row["threshold"]
        if row["method"] == "wino":
            # Official decoder's per-token reacceptance trace; doesn't change logits.
            cfg["method_args"]["wino"]["extra_ff_stats"] = True
    elif row["threshold"] is not None:
        raise ValueError("Saber/COVER must not have a WINO lambda threshold")
    cfg["config_name"] = "repro_" + cell_id(row)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(yaml.safe_dump(cfg, sort_keys=True), encoding="utf-8")
    return cfg


def read_completed(folder, row, spec, gold=None):
    manifest_file = folder / "condition.json"
    if not manifest_file.is_file():
        if folder.exists():
            raise RuntimeError(f"Unfinished run directory must be preserved and investigated: {folder}")
        return None
    info = json.loads(manifest_file.read_text(encoding="utf-8"))
    if info.get("cell") != row or info.get("source_commit") != spec["source_commit"] or info.get("samples") != spec["first_n_samples"]:
        raise ValueError(f"Protocol drift in completed cell {folder}")
    files = info.get("sha256", {})
    required = {"results.jsonl", "effective_config.yaml", "full.log", "run.json"}
    if row["method"] == "wino":
        required.add("flipflop.jsonl")
    if not isinstance(files, dict) or set(files) != required:
        raise ValueError("Incomplete manifest")
    for rel, digest in files.items():
        dest = folder / rel
        if not dest.is_file() or sha256(dest) != digest:
            raise ValueError(f"Missing/tampered file {dest}")
    run_info = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if run_info.get("returncode") != 0:
        raise ValueError(f"Failed run incorrectly marked complete: {folder}")
    raw = load_records(folder / "results.jsonl", spec["first_n_samples"], gold=gold)
    if row["method"] == "wino":
        ff_rows = [json.loads(v) for v in (folder / "flipflop.jsonl").read_text(encoding="utf-8").splitlines()]
        if [v.get("dataset_idx") for v in ff_rows] != list(range(spec["first_n_samples"])):
            raise ValueError(f"WINO trace sample indices invalid in {folder}")
    return info, raw


def run_cell(args, spec, row, vendor, model_path, dataset_path, gold):
    folder = Path(args.out).resolve() / cell_id(row)
    previous = read_completed(folder, row, spec, gold=gold)
    if previous:
        print("SKIP verified", cell_id(row), flush=True)
        return
    folder.mkdir(parents=True, exist_ok=False)
    conf = folder / "effective_config.yaml"
    effective_yaml(vendor, row, args, conf)
    cmd = [sys.executable, "-u", "src/eval.py", "--config", str(conf), "--seed", str(row["seed"])]
    meta = dict(cell=row, command=cmd, cwd=str(vendor), utc_started=utc(), source_commit=spec["source_commit"],
                model_revision=spec["model_revision"], dataset_revision=spec["dataset_revision"],
                status="running", returncode=None)
    write_json(folder / "run.json", meta)
    log = folder / "full.log"
    print("RUN", cell_id(row), flush=True)
    start = time.monotonic()
    with log.open("w", encoding="utf-8") as handle:
        # Never construct a shell command; no silently swallowed error codes.
        proc = subprocess.Popen(cmd, cwd=vendor, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                encoding="utf-8", errors="replace", bufsize=1)
        try:
            for line in proc.stdout:
                handle.write(line)
                handle.flush()
                if "Results saved to" in line or "Accuracy:" in line or "Average Steps:" in line:
                    print(line.rstrip(), flush=True)
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        rc = proc.wait()
    meta.update(utc_finished=utc(), elapsed_seconds=time.monotonic() - start,
                returncode=rc, status=("completed" if rc == 0 else "failed"))
    write_json(folder / "run.json", meta)
    if rc:
        raise RuntimeError(f"Official evaluation failed rc={rc}; preserved logs in {folder}")
    matches = RESULT_PATTERN.findall(log.read_text(encoding="utf-8"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one official result filepath in logs: {folder}; got {matches}")
    original = (vendor / matches[0].strip()).resolve()
    try:
        original.relative_to((vendor / "results").resolve())
    except ValueError as e:
        raise ValueError(f"Unexpected result file outside official results directory: {original}") from e
    if not original.is_file():
        raise FileNotFoundError(original)
    destination = folder / "results.jsonl"
    shutil.copyfile(original, destination)
    records = load_records(destination, spec["first_n_samples"], gold=gold)
    artifacts = ["results.jsonl", "effective_config.yaml", "full.log", "run.json"]
    if row["method"] == "wino":
        ff_matches = re.findall(r"FF stats saved to\\s+([^\\r\\n]+\\.jsonl)", log.read_text(encoding="utf-8"))
        if len(ff_matches) != 1:
            raise RuntimeError(f"Missing official WINO flip-flop trace: {folder}")
        ff_original = (vendor / ff_matches[0].strip()).resolve()
        ff_original.relative_to((vendor / "results").resolve())
        shutil.copyfile(ff_original, folder / "flipflop.jsonl")
        ff_rows = [json.loads(v) for v in (folder / "flipflop.jsonl").read_text(encoding="utf-8").splitlines()]
        if [v.get("dataset_idx") for v in ff_rows] != list(range(spec["first_n_samples"])):
            raise ValueError(f"WINO trace sample indices invalid: {folder}")
        artifacts.append("flipflop.jsonl")
    write_json(folder / "condition.json",
               dict(cell=row, samples=len(records), source_commit=spec["source_commit"],
                    gold_checked=True, source_result=str(original.relative_to(vendor)),
                    sha256={s: sha256(folder / s) for s in artifacts}))
    print("VERIFIED", cell_id(row), flush=True)


def aggregate(verified, spec):
    conditions, pairs = [], []
    for row, records in verified:
        condition = dict(row)
        condition.update(n=len(records), correct=sum(int(r["is_correct"]) for r in records),
                         accuracy=sum(int(r["is_correct"]) for r in records) / len(records),
                         mean_nfe=statistics.mean(r["steps"] for r in records))
        conditions.append(condition)
    data = {(r["model"], r["seed"], r["block"], r["threshold"], r["method"]): records
            for r, records in verified}
    for model, seed, block, threshold, method in list(data):
        if method != "wino":
            continue
        counterpart = data.get((model, seed, block, threshold, "fastdllm"))
        if counterpart is None:
            continue
        win = data[(model, seed, block, threshold, "wino")]
        wins = sum(not a["is_correct"] and b["is_correct"] for a, b in zip(counterpart, win))
        losses = sum(a["is_correct"] and not b["is_correct"] for a, b in zip(counterpart, win))
        pairs.append(dict(model=model, seed=seed, block=block, threshold=threshold, n=len(win),
                          wino_only=wins, fastdllm_only=losses,
                          accuracy_delta_pp=100 * (wins - losses) / len(win),
                          extra_nfe_per_question=statistics.mean(
                              b["steps"] - a["steps"] for a, b in zip(counterpart, win))))
    return conditions, pairs


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit(args, spec, gold=None):
    out = Path(args.out).resolve()
    saved = out / "protocol.json"
    if not saved.is_file():
        raise FileNotFoundError(f"No campaign protocol: {saved}")
    existing = json.loads(saved.read_text(encoding="utf-8"))
    if existing != spec:
        raise RuntimeError("The existing experiment protocol differs from requested parameters")
    done = []
    pending = []
    for row in spec["cells"]:
        folder = out / cell_id(row)
        found = read_completed(folder, row, spec, gold=gold)
        if found is None:
            pending.append(cell_id(row))
        else:
            done.append((row, found[1]))
    conditions, pairs = aggregate(done, spec)
    mechanism = []
    for row, _ in done:
        if row["method"] != "wino":
            continue
        ff_path = out / cell_id(row) / "flipflop.jsonl"
        events = []
        for line in ff_path.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            if not isinstance(item.get("remasks"), list):
                raise ValueError(f"Invalid official FF trace: {ff_path}")
            for event in item["remasks"]:
                if not isinstance(event.get("is_flipflop"), bool):
                    raise ValueError(f"Invalid flip-flop event: {ff_path}")
                events.append(event)
        flips = sum(int(e["is_flipflop"]) for e in events)
        mechanism.append(dict(row, reaccepted_events=len(events), flipflop_events=flips,
                              different_token_events=len(events)-flips,
                              flipflop_fraction=(flips / len(events) if events else None)))
    report = dict(paper="2606.12232", phase=spec["phase"], samples=spec["first_n_samples"],
                  completed_cells=len(done), expected_cells=len(spec["cells"]), pending=pending,
                  full_condition_coverage=len(done) == len(spec["cells"]),
                  gold_rechecked=gold is not None, conditions=conditions, paired=pairs,
                  mechanism=mechanism,
                  scientific_warning="Reduced first-N GSM8K is not a full-dataset reproduction. "
                    "Five inference RNG seeds are not five independently trained models. "
                    "Different NFE budgets cannot be compared as equal-compute.")
    write_json(out / "summary.json", report)
    write_csv(out / "conditions.csv", conditions)
    write_csv(out / "paired.csv", pairs)
    write_csv(out / "mechanism.csv", mechanism)
    print(json.dumps({k: report[k] for k in ("completed_cells", "expected_cells", "full_condition_coverage", "gold_rechecked", "pending")}, indent=2))
    return report


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "run", "audit"))
    p.add_argument("--phase", choices=("pilot", "five-seed"), default="pilot")
    p.add_argument("--model", choices=("llada", "dream"), default="llada")
    p.add_argument("--methods", nargs="+", choices=METHODS, default=["fastdllm", "wino"])
    p.add_argument("--samples", type=int, default=8, help="first N GSM8K test questions (1319 = full test)")
    p.add_argument("--vendor", default=str(ROOT / "vendor/remasking-dllm"))
    p.add_argument("--out", default=str(ROOT / "runs/remasking_repro_pilot"))
    p.add_argument("--source-commit", default=SOURCE_COMMIT)
    p.add_argument("--model-revision", required=True, help="exact 40-hex Hugging Face model revision")
    p.add_argument("--dataset-revision", default=DATASET_REVISION)
    p.add_argument("--model-snapshot", default="", help="local HF snapshots/<exact model revision> dir")
    p.add_argument("--dataset-snapshot", default="", help="local HF snapshots/<exact dataset revision> dir")
    p.add_argument("--gold-parquet", default="", help="optional pinned main/test parquet for independent label audit")
    p.add_argument("--limit-conditions", type=int, default=0, help="0 = all; positive = at most N new cells per invocation")
    p.add_argument("--execute", action="store_true", help="explicitly authorize GPU inference")
    return p


def main():
    args = parser().parse_args()
    spec = protocol(args)
    if args.action == "plan":
        print(json.dumps(dict(expected_cells=len(spec["cells"]), samples_per_cell=args.samples,
                              total_generations=len(spec["cells"]) * args.samples, protocol=spec), indent=2))
        return
    if args.action == "audit":
        gold = None
        if args.gold_parquet:
            gold = load_gold(Path(args.gold_parquet), Path(args.vendor))
        audit(args, spec, gold=gold)
        return
    if not args.execute:
        print("DRY RUN ONLY: no GPU work started. Add --execute after reviewing the plan.")
        print(json.dumps(dict(cells=len(spec["cells"]), first_n=args.samples,
                              commands=["run " + cell_id(x) for x in spec["cells"]]), indent=2))
        return
    vendor, model, dataset, parquet = preflight(args, spec)
    gold = load_gold(parquet, vendor)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    protocol_path = out / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != spec:
        raise RuntimeError("Protocol drift: refusing to overwrite or extend with different settings")
    if not protocol_path.exists():
        write_json(protocol_path, spec)
    verified = 0
    for row in spec["cells"]:
        if args.limit_conditions and verified >= args.limit_conditions:
            break
        prior = read_completed(out / cell_id(row), row, spec, gold=gold)
        if prior is not None:
            continue
        run_cell(args, spec, row, vendor, model, dataset, gold)
        verified += 1
    audit(args, spec, gold=gold)


if __name__ == "__main__":
    main()
