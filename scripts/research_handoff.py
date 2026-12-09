#!/usr/bin/env python3
"""Offline research-integrity checker and review packer (never runs inference).

  python scripts/research_handoff.py verify --strict
  python scripts/research_handoff.py pack --out /workspace/neurips-review.tar.gz

A recorded hash without the original bytes is NOT independent verification.
A saved "completed" status is NOT equivalent to a validated result.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import itertools
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SWEEP = Path("runs/campaign_remasking_gsm8k_sweep64_seed10")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_evidence(root: Path):
    root = root.resolve()
    report = {"aggregate_checks": {}, "grid": {}, "unverified_sources": [], "errors": []}
    for csv, manifest, field in (
        ("outputs/est_evidence.csv", "outputs/est_evidence.manifest.json", "output_csv_sha256"),
        ("outputs/all_evidence.csv", "outputs/evidence_manifest.json", "evidence_sha256"),
    ):
        p, m = root / csv, root / manifest
        if not (p.is_file() and m.is_file()):
            report["aggregate_checks"][csv] = "MISSING"
            report["unverified_sources"].append(str(p if not p.is_file() else m))
            continue
        expected, actual = read_json(m).get(field), digest(p)
        report["aggregate_checks"][csv] = "MATCH" if expected == actual else "MISMATCH"
        if expected != actual:
            report["errors"].append(f"Aggregate digest mismatch: {csv}")

    base = root / SWEEP
    protocol_file, summary_file = base / "protocol.json", base / "summary.json"
    if not protocol_file.is_file() or not summary_file.is_file():
        report["errors"].append("Sweep protocol or summary missing")
        report["grid"]["status"] = "UNAVAILABLE"
        return report
    p, summary = read_json(protocol_file), read_json(summary_file)
    grid = list(itertools.product(p["seeds"], p["block_lengths"], p["unmasking_thresholds"], p["methods"]))
    expected = {(seed, block, float(t), method) for seed, block, t, method in grid}
    found, raw_good, missing_files, stats, records_n = set(), 0, [], [], 0
    for condition in summary.get("conditions", []):
        k = (condition["seed"], condition["block_length"], float(condition["unmasking_threshold"]), condition["method"])
        if k not in expected or k in found:
            report["errors"].append(f"Unexpected or duplicate condition: {k}")
            continue
        found.add(k)
        label = f"llada_gsm8k_{k[3]}_block{k[1]}_seed{k[0]}_threshold{k[2]}"
        directory = base / label
        valid_metadata = True
        mf, run = directory / "condition.json", directory / "run.json"
        if not mf.is_file() or read_json(mf) != condition:
            report["errors"].append(f"Condition manifest absent/mismatched: {label}")
            valid_metadata = False
        if not run.is_file() or read_json(run).get("returncode") != 0:
            report["errors"].append(f"Successful run record absent: {label}")
            valid_metadata = False
        files = condition.get("files", {})
        if len(files) != 1:
            report["errors"].append(f"Expected one raw result: {label}")
            continue
        rel, expected_hash = next(iter(files.items()))
        rel_path = Path(rel)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            report["errors"].append(f"Unsafe result path: {label}")
            continue
        source = base / rel_path
        if not source.is_file():
            missing_files.append(str(source.relative_to(root)))
            continue
        if digest(source) != expected_hash:
            report["errors"].append(f"SHA256 mismatch: {source.relative_to(root)}")
            continue
        try:
            samples = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
            n = p["num_samples"]
            if len(samples) != n or [r.get("index") for r in samples] != list(range(n)):
                raise ValueError(f"expected indices 0..{n - 1}, got {len(samples)} samples")
            if any(type(r.get("is_correct")) is not bool or type(r.get("steps")) is not int
                   or r["steps"] <= 0 or not isinstance(r.get("full_response"), str) for r in samples):
                raise ValueError("missing or invalid fields")
        except (ValueError, KeyError, TypeError) as exc:
            report["errors"].append(f"Invalid rows for {label}: {exc}")
            continue
        if valid_metadata:
            raw_good += 1
            records_n += len(samples)
            stats.append({"method": k[3], "block_length": k[1], "threshold": k[2],
                          "correct": sum(r["is_correct"] for r in samples), "n": len(samples),
                          "mean_author_steps": sum(r["steps"] for r in samples) / len(samples)})
    if found != expected:
        report["errors"].append(f"Condition coverage differs: {len(found)}/{len(expected)}")
    report["grid"] = {
        "registered": len(expected), "manifest_conditions": len(found),
        "independently_verified_raw_conditions": raw_good,
        "independently_verified_predictions": records_n,
        "missing_raw_files": missing_files, "verified_metrics": stats,
        "status": "VERIFIED" if raw_good == len(expected) and not report["errors"] else "INCOMPLETE",
    }
    report["unverified_sources"].extend(missing_files)
    if (root / "runs/campaign/setup/llada_weights_manifest.json").is_file():
        report["unverified_sources"].append("Model weights: hashes recorded, model bytes absent from review archive")
    if (root / "outputs/est_evidence.manifest.json").is_file():
        report["unverified_sources"].append("EST source ZIPs: hashes recorded, ZIP bytes absent from review archive")
    return report


def safe_files(root: Path):
    allowed = (".github", "catalog", "docs", "notebooks", "research", "scripts",
               "spaces", "tasks", "tests", "runs", "outputs")
    excluded = {".git", "__pycache__", ".pytest_cache", ".ipynb_checkpoints", "agents", "vendor",
                "inputs", "checkpoints", "node_modules", ".venv", ".venvs", "pre_restore"}
    for dirname in allowed:
        folder = root / dirname
        if not folder.exists():
            continue
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            relative = path.relative_to(root)
            if any(part in excluded or part.startswith("backup_") for part in relative.parts):
                continue
            if path.name.startswith(".env") or path.suffix.lower() in {
                ".pem", ".key", ".safetensors", ".pt", ".pth", ".ckpt", ".bin"
            }:
                continue
            if path.stat().st_size > 64 * 1024 * 1024:
                continue
            yield path
    for name in ("AGENTS.md", "README.md", "pyproject.toml", ".gitignore", "LICENSE"):
        file = root / name
        if file.is_file():
            yield file


def pack(root: Path, destination: Path):
    root, destination = root.resolve(), destination.resolve()
    if destination.exists():
        raise FileExistsError(f"Refusing overwrite: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    evidence = check_evidence(root)
    hashes = {}
    with tarfile.open(destination, "w:gz") as archive:
        for path in safe_files(root):
            payload = path.read_bytes()
            rel = path.relative_to(root).as_posix()
            hashes[rel] = hashlib.sha256(payload).hexdigest()
            info = tarfile.TarInfo(f"{root.name}/{rel}")
            info.size, info.mode = len(payload), 0o644
            archive.addfile(info, io.BytesIO(payload))
        manifest = json.dumps({
            "sha256_by_relative_path": hashes, "evidence_audit": evidence,
            "notice": "PRIVATE review archive; inspect contents for secrets and personal information before sharing"
        }, indent=2).encode()
        info = tarfile.TarInfo(f"{root.name}/HANDOFF_SHA256_MANIFEST.json")
        info.size = len(manifest)
        archive.addfile(info, io.BytesIO(manifest))
    return {"path": str(destination), "sha256": digest(destination),
            "included_files": len(hashes), "evidence_status": evidence["grid"].get("status"),
            "notice": "Not certified safe for public release: manually inspect research logs."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "pack"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.action == "pack":
        if args.out is None:
            parser.error("pack requires --out")
        result = pack(args.root, args.out)
    else:
        result = check_evidence(args.root)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if args.action == "verify" and args.strict and (
        result["errors"] or result["grid"].get("status") != "VERIFIED"
    ):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
