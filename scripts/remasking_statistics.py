#!/usr/bin/env python3
"""Read-only, seeded nested bootstrap for source-audited remasking experiment cells.

No GPU; never generates model outputs, guesses missing experiments or changes raw data.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sp = importlib.util.spec_from_file_location("repro", HERE / "remasking_repro.py")
repro = importlib.util.module_from_spec(sp)
sp.loader.exec_module(repro)


def wilson_95(k, n):
    if n < 1:
        raise ValueError("Empty group")
    p = k / n
    z = 1.959963984540054
    den = 1 + z*z/n
    center = (p + z*z/(2*n)) / den
    radius = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return (center - radius, center + radius)


def quantile(sorted_values, p):
    if not sorted_values:
        raise ValueError("No bootstrap samples")
    loc = (len(sorted_values) - 1) * p
    lo = int(math.floor(loc))
    hi = int(math.ceil(loc))
    return sorted_values[lo] + (loc - lo) * (sorted_values[hi] - sorted_values[lo])


def nested_pair_bootstrap(pairs_by_seed, repetitions=3000, seed=20261210):
    """Resample inference seeds and, within each, paired questions together.

    This preserves within-question dependence while capturing differences across
    inference seeds; it does not pretend seeds are fresh pretrained weights.
    """
    if not pairs_by_seed:
        raise ValueError("No paired observations")
    if repetitions < 100:
        raise ValueError("Need at least 100 bootstrap replicates")
    rng = random.Random(seed)
    paired = sorted(pairs_by_seed.items())
    means_acc = []
    means_nfe = []
    for _ in range(repetitions):
        aa = []
        nn = []
        for __ in range(len(paired)):
            _, observations = paired[rng.randrange(len(paired))]
            for ___ in range(len(observations)):
                d_accuracy, d_nfe = observations[rng.randrange(len(observations))]
                aa.append(d_accuracy)
                nn.append(d_nfe)
        means_acc.append(100 * statistics.mean(aa))
        means_nfe.append(statistics.mean(nn))
    means_acc.sort()
    means_nfe.sort()
    return dict(delta_accuracy_ci_low_pp=quantile(means_acc, 0.025),
                delta_accuracy_ci_high_pp=quantile(means_acc, 0.975),
                extra_nfe_ci_low=quantile(means_nfe, 0.025),
                extra_nfe_ci_high=quantile(means_nfe, 0.975),
                bootstrap_replicates=repetitions, bootstrap_rng_seed=seed)


def output_csv(path, records):
    if not records:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        w = csv.DictWriter(file, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-dir", required=True, help="Local copy of a Modal experiment-volume campaign")
    parser.add_argument("--repetitions", type=int, default=3000)
    parser.add_argument("--out-dir", default="", help="Writes an analysis/ subdirectory by default")
    args = parser.parse_args()
    root = Path(args.in_dir).resolve()
    src = root / "protocol.json"
    if not src.is_file():
        raise FileNotFoundError(f"Missing immutable experiment protocol {src}")
    protocol = json.loads(src.read_text(encoding="utf-8"))
    by_group = defaultdict(dict)
    cases = []
    missing = []
    for row in protocol["cells"]:
        folder = root / repro.cell_id(row)
        found = repro.read_completed(folder, row, protocol, gold=None)
        if found is None:
            missing.append(repro.cell_id(row))
            continue
        _, records = found
        key = (row["model"], row["block"], row["threshold"], row["method"])
        if row["seed"] in by_group[key]:
            raise RuntimeError(f"Duplicate inference seed for {key}")
        by_group[key][row["seed"]] = records
        correct = sum(int(r["is_correct"]) for r in records)
        lo, hi = wilson_95(correct, len(records))
        cases.append(dict(**row, n=len(records), correct=correct, accuracy_pct=100*correct/len(records),
                          wilson_low_pct=100*lo, wilson_high_pct=100*hi,
                          mean_nfe=statistics.mean(r["steps"] for r in records)))

    grouped = []
    for key in sorted(by_group, key=str):
        model, block, threshold, method = key
        per_seed = by_group[key]
        total = sum(len(rows) for rows in per_seed.values())
        correct = sum(int(r["is_correct"]) for rows in per_seed.values() for r in rows)
        group_acc = [100 * statistics.mean(int(r["is_correct"]) for r in rows)
                     for rows in per_seed.values()]
        mean_nfe = statistics.mean(r["steps"] for rows in per_seed.values() for r in rows)
        grouped.append(dict(model=model, block=block, threshold=threshold, method=method,
                            inference_seeds=len(per_seed), questions_per_seed=protocol["first_n_samples"],
                            accuracy_mean_pct=statistics.mean(group_acc),
                            accuracy_sd_across_seeds_pct=(statistics.stdev(group_acc) if len(group_acc)>1 else None),
                            pooled_correct=correct, pooled_count=total, mean_nfe=mean_nfe,
                            complete_five_seeds=(len(per_seed)==5)))

    comparison = []
    for (model, block, threshold, method), wino_seeds in sorted(by_group.items(), key=lambda p: str(p[0])):
        if method != "wino":
            continue
        fast_seeds = by_group.get((model, block, threshold, "fastdllm"), {})
        paired = {}
        for seed in sorted(wino_seeds.keys() & fast_seeds.keys()):
            fast = fast_seeds[seed]
            wino = wino_seeds[seed]
            if [r["index"] for r in fast] != [r["index"] for r in wino]:
                raise RuntimeError("Not the same sample indices")
            paired[seed] = [(int(b["is_correct"])-int(a["is_correct"]),
                             b["steps"]-a["steps"]) for a,b in zip(fast,wino)]
        if not paired:
            continue
        items = [v for seed_rows in paired.values() for v in seed_rows]
        wins = sum(d>0 for d,_ in items)
        losses = sum(d<0 for d,_ in items)
        result = dict(model=model, block=block, threshold=threshold,
                      paired_inference_seeds=len(paired), matched_questions=len(items),
                      wino_only_correct=wins, fastdllm_only_correct=losses,
                      delta_accuracy_pp=100*statistics.mean(d for d,_ in items),
                      extra_nfe_per_question=statistics.mean(n for _,n in items))
        result.update(nested_pair_bootstrap(paired,args.repetitions))
        result["complete_five_seeds"]=len(paired)==5
        comparison.append(result)

    # Strictly descriptive Pareto dominance within the same model/block.
    # No interpolation, equal-compute claims, extrapolation or statistical significance.
    for row in grouped:
        candidates = [b for b in grouped if b["model"]==row["model"] and b["block"]==row["block"]
                      and b["complete_five_seeds"]]
        row["pareto_on_observed_settings"] = (
            None if not row["complete_five_seeds"] else not any(
                other is not row and other["mean_nfe"] <= row["mean_nfe"] and
                other["accuracy_mean_pct"] >= row["accuracy_mean_pct"] and
                (other["mean_nfe"] < row["mean_nfe"] or
                 other["accuracy_mean_pct"] > row["accuracy_mean_pct"])
                for other in candidates
            )
        )
    complete = not missing
    report = dict(paper=protocol["paper"], phase=protocol["phase"],
                  sample_scope=f"first {protocol['first_n_samples']} of 1319 GSM8K test questions",
                  full_dataset=protocol["first_n_samples"] == 1319,
                  expected_cells=len(protocol["cells"]), verified_cells=len(cases), missing=missing,
                  complete_conditions=complete, result_status=("complete" if complete else "partial"),
                  by_seed=cases, settings=grouped, paired=comparison,
                  limitations=[
                      "Accuracy–NFE comparisons are descriptive; extra NFEs mean extra compute.",
                      "Repeated inference RNG seeds on a single pretrained checkpoint, not independent model training.",
                      "Bootstrap resamples inference seeds and paired questions; it cannot substitute for full test-set coverage.",
                      "A claimed new falsification requires a new contradicted, registered claim; the paper already notes weak short-block gains.",
                      "Do not pool wall time across mixed GPU hardware or infer speed solely from model calls."
                  ])
    dest = Path(args.out_dir).resolve() if args.out_dir else root / "analysis"
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite an existing analysis: {dest}")
    dest.mkdir(parents=True)
    repro.write_json(dest / "analysis.json", report)
    output_csv(dest / "by_seed.csv", cases)
    output_csv(dest / "frontier.csv", grouped)
    output_csv(dest / "paired_bootstrap.csv", comparison)
    lines = ["# Remasking accuracy–compute audit", "",
             f"Source: {root}", f"Verified: {len(cases)}/{len(protocol['cells'])} conditions",
             f"Scope: {report['sample_scope']}", f"Overall status: {report['result_status']}", "",
             "All values are computed from SHA-256-audited original per-sample JSONL, not generated estimates.",
             "Paired bootstrap resamples inference seeds and questions; it is descriptive, not a proof of model-weight variability.",
             "", "## Paired WINO minus Fast-dLLM"]
    for row in comparison:
        lines.append(f"- BL={row['block']}, threshold={row['threshold']}: "
                     f"delta={row['delta_accuracy_pp']:.2f} pp "
                     f"(bootstrap 95% [{row['delta_accuracy_ci_low_pp']:.2f}, "
                     f"{row['delta_accuracy_ci_high_pp']:.2f}]); "
                     f"extra NFE={row['extra_nfe_per_question']:.2f}; "
                     f"{row['paired_inference_seeds']} paired inference seeds.")
    lines.extend(["", "## Boundaries"] + [f"- {s}" for s in report["limitations"]])
    (dest / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(json.dumps(dict(output=str(dest), verified=len(cases),
                          expected=len(protocol["cells"]), paired=len(comparison)), indent=2))


if __name__ == "__main__":
    main()
