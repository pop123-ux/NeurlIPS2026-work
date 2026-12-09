#!/usr/bin/env python3
"""Read-only evidence audit and Table 5 aggregation from actual Modal run ZIPs.

This never labels independent TFN/MACE baselines as the EST author's exact
TFN/MACE recipe. No synthetic results may be imported into production reports.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

AUTHOR_SHA = "39a2d9deb1c7cc08a4c0cc6a804ea97585907bb65344d0d2e503b9c3df71c9e2"
EST_SHA = "4c236bf6c30f91c34746ca286d606432a257c5810f09d35fdca0ada484df37e1"
FOLDS = (3, 10)
SEEDS = set(range(5))


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_number(value, name, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Invalid measured {name}: {value!r}")
    if minimum is not None and value < minimum - 1e-8:
        raise ValueError(f"Out-of-range {name}: {value}")
    if maximum is not None and value > maximum + 1e-8:
        raise ValueError(f"Out-of-range {name}: {value}")
    return float(value)


class Archive:
    def __init__(self, path):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.digest = digest(self.path)
        self.zf = zipfile.ZipFile(self.path)
        if self.zf.testzip() is not None:
            raise ValueError(f"CRC failure in {self.path}")
        names = self.zf.namelist()
        for name in names:
            parts = PurePosixPath(name)
            if parts.is_absolute() or ".." in parts.parts or '\\' in name:
                raise ValueError(f"Unsafe ZIP path: {name}")
        self.names = [n for n in names if not n.endswith("/")]
        if len(set(self.names)) != len(self.names):
            raise ValueError(f"Duplicate members in ZIP: {self.path}")

    def names_end(self, suffix):
        return [n for n in self.names if n.endswith(suffix)]

    def one(self, suffix):
        matches = self.names_end(suffix)
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one {suffix}, got {matches}")
        return matches[0]

    def json(self, suffix):
        return json.loads(self.zf.read(self.one(suffix)))

    def read(self, suffix):
        return self.zf.read(self.one(suffix))

    def close(self):
        self.zf.close()


def pick_number(record, *keys):
    for key in keys:
        if key in record and record[key] is not None:
            return int(record[key])
    raise ValueError(f"Missing one of {keys} in result row: {sorted(record)}")


def est_audit(path, author_path=None):
    a = Archive(path)
    try:
        results = a.json("raw_results.json")
        raw = results.get("records")
        if not isinstance(raw, list):
            raise ValueError("EST author raw_results.json does not contain records[]")
        parsed = []
        key_seen = set()
        for row in raw:
            fold = pick_number(row, "fold", "n", "symmetry_order")
            seed = pick_number(row, "seed", "training_seed")
            data_seed = row.get("data_seed", row.get("phase_seed", 0))
            if type(data_seed) is not int:
                raise ValueError(f"Invalid EST data_seed: {data_seed!r}")
            pair = (fold, seed, data_seed)
            if pair in key_seen:
                raise ValueError(f"Duplicate EST measured run: {pair}")
            key_seen.add(pair)
            final = row.get("final", {})
            if not isinstance(final, dict):
                raise ValueError("Missing EST final measurement")
            accuracy = ensure_number(final.get("accuracy_pct"), "EST accuracy", 0, 100)
            margin = final.get("minimum_logit_margin")
            ce = final.get("cross_entropy")
            parsed.append({
                "fold": fold, "model": "EST", "seed": seed, "data_seed": data_seed,
                "readout": "author_original", "accuracy_pct": accuracy,
                "cross_entropy": ensure_number(ce, "cross entropy", 0) if ce is not None else None,
                "minimum_logit_margin": ensure_number(margin, "minimum logit margin") if margin is not None else None,
                "source": "Modal EST author ZIP / raw_results.json",
            })
        checkpoints = [n for n in a.names if n.endswith(".pt")]
        history_counts = []
        for row in raw:
            history = row.get("history")
            if isinstance(history, list):
                history_counts.append(len(history))
            elif isinstance(history, dict) and isinstance(history.get("train_accuracy"), list):
                history_counts.append(len(history["train_accuracy"]))
        runmeta = {}
        run_checks = {}
        for part in ("numerical_tests", "benchmark"):
            filename = f"{part}/run.json"
            matches = a.names_end(filename)
            if len(matches) == 1:
                runmeta[part] = json.loads(a.zf.read(matches[0]))
                run_checks[f"{part}_returncode_zero"] = runmeta[part].get("returncode") == 0
            else:
                run_checks[f"{part}_returncode_zero"] = None
            log_matches = a.names_end(f"{part}/full.log")
            run_checks[f"{part}_full_log_exists_nonempty"] = (
                len(log_matches) == 1 and len(a.zf.read(log_matches[0])) > 0
            )
        numlog = a.names_end("numerical_tests/full.log")
        tests_ran = None
        if len(numlog) == 1:
            txt = a.zf.read(numlog[0]).decode("utf-8", errors="replace")
            match = re.search(r"Ran\s+(\d+)\s+tests?\s+in", txt)
            if match:
                tests_ran = int(match.group(1))
            run_checks["numerical_tests_logged_OK"] = bool(re.search(r"(?m)^OK\s*$", txt))
        else:
            run_checks["numerical_tests_logged_OK"] = False
        protocol_matches = a.names_end("protocol.json")
        protocol = json.loads(a.zf.read(protocol_matches[0])) if len(protocol_matches) == 1 else {}
        source_logged = protocol.get("author_archive_sha256")
        author_digest = digest(author_path) if author_path and Path(author_path).is_file() else None
        report = {
            "archive": str(path), "sha256": a.digest,
            "memo_hash_matches": a.digest == EST_SHA,
            "record_count": len(raw), "checkpoint_count": len(checkpoints),
            "fold_seed_data_pairs": sorted([list(x) for x in key_seen]),
            "coverage_3_10_100_5seeds": all(
                {(x["seed"], x["data_seed"]) for x in parsed if x["fold"] == f} ==
                {(s, 0) for s in SEEDS} for f in (3, 10, 100)
            ) and len(parsed) == 15,
            "all_final_train_accuracy_100": len(parsed) == 15 and all(x["accuracy_pct"] == 100 for x in parsed),
            "history_lengths_present": history_counts,
            "all_histories_1500_if_available": len(history_counts) == 15 and all(x == 1500 for x in history_counts),
            "author_sha_in_protocol": source_logged,
            "protocol_source_matches_expected": source_logged == AUTHOR_SHA,
            "private_author_file_sha": author_digest,
            "private_author_file_matches_expected": author_digest == AUTHOR_SHA if author_digest else None,
            "subprocess_checks": run_checks,
            "numerical_tests_logged_count": tests_ran,
            "archive_entry_count": len(a.names),
            "in_sample_only": True,
            "checks_sufficient_for_est_run_acceptance": False,
            "remaining_uncertainty": [
                "This is a two-example in-sample fit, not a held-out molecular benchmark.",
                "Actual checkpoints are counted and ZIP CRC checked; model-weight equivalence is not proven by name/count.",
            ],
        }
        report["checks_sufficient_for_est_run_acceptance"] = (
            report["memo_hash_matches"] and report["coverage_3_10_100_5seeds"]
            and report["checkpoint_count"] == 15
            and report["protocol_source_matches_expected"]
            and all(value is True for value in run_checks.values())
            and tests_ran == 5
        )
        if not report["all_histories_1500_if_available"]:
            report["remaining_uncertainty"].append("15 complete 1500-epoch training histories not directly established by this JSON format.")
        if not report["checks_sufficient_for_est_run_acceptance"]:
            report["remaining_uncertainty"].append("Original execution logs/tests/coverage require independent review.")
        return report, parsed
    finally:
        a.close()


def baseline_audit(path):
    a = Archive(path)
    try:
        summary = a.json("summary.json")
        records = summary.get("records")
        if not isinstance(records, list):
            raise ValueError("Baseline summary.json lacks records[]")
        parsed, seen = [], set()
        for row in records:
            fold = pick_number(row, "fold")
            seed = pick_number(row, "seed")
            model = row.get("model", "").upper()
            readout = row.get("readout")
            if model not in ("TFN", "MACE") or readout != "original":
                raise ValueError(f"Unexpected baseline model/readout: {model}/{readout}")
            key = (fold, model, seed, readout)
            if key in seen:
                raise ValueError(f"Duplicate baseline result: {key}")
            seen.add(key)
            final = row.get("final")
            if not isinstance(final, dict):
                raise ValueError(f"Missing baseline final metrics: {key}")
            parsed.append({
                "fold": fold, "model": model, "seed": seed,
                "data_seed": row.get("data_seed"), "readout": readout,
                "accuracy_pct": ensure_number(final.get("accuracy_pct"), "baseline accuracy", 0, 100),
                "cross_entropy": ensure_number(final.get("cross_entropy"), "baseline CE", 0),
                "minimum_logit_margin": ensure_number(final.get("margin"), "baseline margin"),
                "source": "Modal TFN/MACE pinned independent baseline",
            })
        expected = {(f, model, s, "original") for f in FOLDS for model in ("TFN", "MACE") for s in SEEDS}
        ppaths = [x for x in a.names if x.endswith("protocol.json")]
        prot = json.loads(a.zf.read(ppaths[0])) if len(ppaths) == 1 else {}
        mpaths = a.names_end("launch_manifest.json")
        launch = json.loads(a.zf.read(mpaths[0])) if len(mpaths) == 1 else {}
        chkpts = [x for x in a.names if x.endswith("checkpoint.pt")]
        fpaths = a.names_end("modal_driver.log")
        logs = [x for x in a.names if x.endswith("/metrics.json")]
        exit0 = launch.get("exit_code") == 0
        pinned_commit = "e1c710ec8016cabe547f696bfc9cfdc259a46b91"
        source_commit_ok = prot.get("baseline_commit") == pinned_commit
        modal_provenance_ok = (
            launch.get("platform") == "Modal"
            and launch.get("mode") == "FIVE-SEED MATCHED BASELINES"
            and isinstance(launch.get("gpu"), str) and bool(launch.get("gpu"))
            and isinstance(launch.get("command"), list)
            and "tasks/est_baselines.py" in launch.get("command", [])
            and "--execute" in launch.get("command", [])
            and str(prot.get("configuration", {}).get("epochs", "")) == "1500"
        )
        per_fit_files_verified = False
        if len(logs) == 20:
            per_fit = [json.loads(a.zf.read(name)) for name in logs]
            # Author-derived, saved per-fit run records, not empty JSON placeholders.
            per_fit_files_verified = all(
                isinstance(x, dict)
                and isinstance(x.get("final"), dict)
                and isinstance(x.get("history"), list) and len(x["history"]) > 0
                and x.get("model") in ("TFN", "MACE") for x in per_fit
            )
        report = {
            "archive": str(path), "sha256": a.digest, "record_count": len(records),
            "coverage_20_expected": seen == expected,
            "checkpoint_count": len(chkpts),
            "per_fit_metrics_json_count": len(logs),
            "source_sha_matches_author": prot.get("author_archive_sha256") == AUTHOR_SHA,
            "baseline_repo_revision": prot.get("baseline_commit"),
            "baseline_repo_commit_matches_pin": source_commit_ok,
            "modal_and_training_config_provenance_ok": modal_provenance_ok,
            "per_fit_metrics_parsed_and_nonempty": per_fit_files_verified,
            "aggregation_backend": prot.get("aggregation_backend"),
            "modal_launcher_exit_code_zero": exit0,
            "modal_launcher_log_nonempty": len(fpaths) == 1 and len(a.zf.read(fpaths[0])) > 0,
            "original_joshi_baselines_not_est_author_exact_recipe": True,
        }
        report["evidence_complete"] = (
            report["coverage_20_expected"] and len(chkpts) == 20
            and len(logs) == 20 and report["source_sha_matches_author"]
            and source_commit_ok and modal_provenance_ok and per_fit_files_verified
            and exit0 and report["modal_launcher_log_nonempty"]
        )
        return report, parsed
    finally:
        a.close()


def grouped(rows):
    res = []
    by = defaultdict(list)
    for row in rows:
        if row["fold"] in FOLDS:
            by[(row["fold"], row["model"])].append(row)
    for (fold, model), rr in sorted(by.items()):
        accuracy = [x["accuracy_pct"] for x in rr]
        margins = [x["minimum_logit_margin"] for x in rr if x["minimum_logit_margin"] is not None]
        res.append({
            "fold": fold, "model": model, "n": len(rr),
            "mean_accuracy_pct": statistics.mean(accuracy),
            "sd_accuracy_pct": statistics.stdev(accuracy) if len(accuracy) > 1 else None,
            "mean_minimum_logit_margin": statistics.mean(margins) if margins else None,
            "positive_margin_fits": sum(x > 1e-6 for x in margins),
            "margin_observations": len(margins),
        })
    return res


def verdict(ests, bases, eaudit, baudit):
    if not eaudit["checks_sufficient_for_est_run_acceptance"]:
        return "INCONCLUSIVE: EST original logs/conditions are not fully verified"
    if not baudit["evidence_complete"]:
        return "INCONCLUSIVE: TFN/MACE baseline artifacts incomplete"
    if any(x["accuracy_pct"] < 95 for x in ests if x["fold"] in FOLDS):
        return "CANDIDATE_DISCREPANCY: EST below expected training accuracy; investigate parity"
    if any(x["accuracy_pct"] > 75 and x["minimum_logit_margin"] > 1e-6 for x in bases):
        return "CANDIDATE_DISCREPANCY: positive-margin baseline above chance; examine implementation/readout parity"
    return "CONSISTENT_WITH_TABLE_5_UNDER_INDEPENDENT_MATCHED_BASELINES_NOT_AUTHOR_EXACT"


def render_markdown(summary, groups):
    lines = ["# EST Table 5 measured comparison (not automatically an exact author replication)", "",
             f"**Scientific status:** {summary['verdict']}", "",
             "Reported Table 5: EST 100%, TFN/MACE 50% for the targeted 3-/10-fold cases.",
             "The present results are *in-sample binary classification of two training graphs*, not generalization.",
             "The pinned public TFN/MACE source is a matched independent protocol, not the unreleased exact EST-paper baseline recipe.",
             "The conclusion concerns lack of meaningful baseline separation, not exact reproduction of every reported 50% argmax accuracy: floating-point ties can change accuracy on two examples.", "",
             "| Symmetry order | Model | Independent seeds | Accuracy mean ± SD (%) | Mean minimum logit margin | Positive-margin fits |", "|---|---|---:|---:|---:|---:|"]
    for g in groups:
        sd = g["sd_accuracy_pct"]
        margin = g["mean_minimum_logit_margin"]
        lines.append(f"| {g['fold']} | {g['model']} | {g['n']} | {g['mean_accuracy_pct']:.2f} ± {sd:.2f} | {margin:.5f} | {g['positive_margin_fits']}/{g['margin_observations']} |" if sd is not None and margin is not None else f"| {g['fold']} | {g['model']} | {g['n']} | {g['mean_accuracy_pct']:.2f} | {margin if margin is not None else 'unavailable'} | {g['positive_margin_fits']}/{g['margin_observations']} |")
    lines.extend(["", "## Audit evidence", "", "```json", json.dumps({"est":summary["est_audit"],"baseline":summary["baseline_audit"]}, indent=2), "```", "",
                  "## Interpretation guardrails", "", "- 50% accuracy can reflect numerically tied logits. Read out both margins and cross-entropy, not accuracy alone.",
                  "- Training accuracy on the two original graphs does not prove generalization to unseen graphs.",
                  "- Some geometry orders and initialization seeds can differ; never conflate n=100 (extension) with the registered n=3/10 claim.",
                  "- If a public baseline exceeds chance, audit whether graph readout, model depth, degree limit, optimizer and source graph generation genuinely match the author comparison.",
                  "- Do not redistribute Junyi An's private ZIP without explicit permission.", ""])
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--est-zip", type=Path, required=True)
    p.add_argument("--baseline-zip", type=Path)
    p.add_argument("--author-zip", type=Path)
    p.add_argument("--audit-only", action="store_true")
    p.add_argument("--output", type=Path)
    a = p.parse_args(argv)
    est, est_rows = est_audit(a.est_zip, a.author_zip)
    if a.audit_only:
        print(json.dumps({"est_audit": est, "registered_claim_covered_by_est_alone": False}, indent=2))
        return 0 if est["checks_sufficient_for_est_run_acceptance"] else 2
    if not a.baseline_zip or not a.output:
        p.error("Comparison mode requires --baseline-zip and --output")
    baseline, base_rows = baseline_audit(a.baseline_zip)
    all_rows = [r for r in est_rows if r["fold"] in FOLDS] + base_rows
    groups = grouped(all_rows)
    expected_rows = {(f,m) for f in FOLDS for m in ("EST", "TFN", "MACE")}
    if {(g["fold"],g["model"]) for g in groups} != expected_rows:
        raise ValueError("Missing fold/model combination from measured ZIP data")
    claim = verdict(est_rows, base_rows, est, baseline)
    result = {
        "paper_id": "2505.23086", "registered_claim": "Table 5 3-/10-fold EST vs TFN/MACE L=1",
        "verdict": claim, "est_audit": est, "baseline_audit": baseline,
        "groups": groups, "in_sample_two_examples": True,
        "original_author_tf_mace_recipe_recovered": False,
    }
    if a.output.exists():
        p.error("Refusing to overwrite existing report directory")
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "summary.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    with (a.output / "measurements.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader(); writer.writerows(all_rows)
    with (a.output / "table5_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer=csv.DictWriter(f, fieldnames=list(groups[0].keys()))
        writer.writeheader(); writer.writerows(groups)
    (a.output / "REPORT.md").write_text(render_markdown(result,groups), encoding="utf-8")
    print(json.dumps({"report": str(a.output), "verdict": claim, "models": len(groups),
                      "est_measured_fits": len(est_rows), "baseline_measured_fits": len(base_rows)}, indent=2))
    return 0 if claim.startswith("CONSISTENT") else 2


if __name__ == "__main__":
    raise SystemExit(main())
