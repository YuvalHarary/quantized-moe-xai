#!/usr/bin/env python3
"""
The stability table and the table of cheaper attributions for the best tree within 96 kB, beside the trees of the
supplement (scripts/l40_budget_tree96.sbatch). Needs only the result files; no GPU and no data.

  stability.csv   one row per tree: decisions kept and agreement with the 512-permutation explanation of the error-free
                  read at the three error rates of the simulator (src/robustness_simulator.py; "none" is a
                  128-permutation estimate of the error-free read), and the median number of 5-mers removed before the
                  species changes (src/robustness.py)
  cheap.csv       one row per tree and attribution: agreement with the 512-permutation reference of
                  gradient x input, leave-one-out and 2, 8 and 32 permutations (src/cheap_explain.py, 468 reads), and of
                  2 to 512 permutations with the reference and between two independent estimates
                  (src/permutation_budget.py, the same 468 reads and all reads)

Each table ends with the mean over the five folds of the 96 kB tree (first seed).

    python src/permutation_budget_table.py --out_dir results/budget_c96
"""

import argparse
import csv
import glob
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")


def read_json(*parts):
    path = os.path.join(RESULTS, *parts)
    if not os.path.exists(path):
        return None
    with open(path) as handle:
        return json.load(handle)


def read_csv(*parts):
    path = os.path.join(RESULTS, *parts)
    if not os.path.exists(path):
        return []
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def write(path, rows):
    fields = []
    for row in rows:
        fields += [key for key in row if key not in fields]
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def mean_row(rows, label, keep=()):
    """Mean of the numeric cells of `rows`; the cells named in `keep` are copied from the first row."""
    out = {"tree": label}
    for key in rows[0]:
        if key in keep:
            out[key] = rows[0][key]
        elif key != "tree":
            values = [row[key] for row in rows if isinstance(row.get(key), (int, float))]
            out[key] = round(sum(values) / len(values), 4) if len(values) == len(rows) else ""
    return out


def stability_row(label, simulator, removal):
    row = {"tree": label}
    if simulator:
        errors = simulator["errors"]
        keys = [key for key in errors if key != "errfree"]             # quality shifts 0, -7, -19: 0.2%, 1%, 5%
        row["reads"] = simulator["reads"]
        for name, key in zip(("0.2%", "1%", "5%"), keys):
            row[f"substitution_rate_{name}"] = round(100 * errors[key]["substitution_rate"], 2)
        for name, key in zip(("0.2%", "1%", "5%"), keys):
            row[f"decisions_kept_{name}"] = round(100 * errors[key]["decision_kept"], 1)
        row["agreement_none"] = round(errors["errfree"]["agreement"], 4)
        for name, key in zip(("0.2%", "1%", "5%"), keys):
            row[f"agreement_{name}"] = round(errors[key]["agreement"], 4)
        row["top10_shared_none"] = round(errors["errfree"]["top10_shared"], 3)
    if removal:
        fragility = removal["fragility"]
        row["removed_highest_ranked"] = fragility["removed_by_attribution"]["median"]
        row["removed_random"] = fragility["removed_at_random"]["median"]
        row["removal_reads"] = fragility["reads"]
        row["agreement_128_uniform_errors_none"] = round(removal["errors"]["0.0"]["agreement"], 4)
    return row


def cheap_rows(label, cheap, budget):
    rows = []
    names = {"gradient": "gradient x input", "leave-one-out": "leave-one-out", "shapley-2": "2 permutations",
             "shapley-8": "8 permutations", "shapley-32": "32 permutations"}
    if cheap:
        for key, name in names.items():
            method = cheap["methods"][key]
            rows.append({"tree": label, "source": "cheap_explain.py", "reads": cheap["reads"], "attribution": name,
                         "evaluations": round(method["evaluations"]),
                         "agreement_with_reference": round(method["agreement_with_reference"], 4),
                         "top10_with_reference": round(method["top10_shared_with_reference"], 3)})
    for line in budget:
        rows.append({"tree": label, "source": "permutation_budget.py", "reads": int(line["reads"]),
                     "attribution": f"{line['permutations']} permutations", "evaluations": round(float(line["evaluations"])),
                     "agreement_with_reference": round(float(line["agreement_with_reference"]), 4),
                     "agreement_with_reference_low": round(float(line["agreement_with_reference_low"]), 4),
                     "agreement_with_reference_high": round(float(line["agreement_with_reference_high"]), 4),
                     "agreement_with_reference_q05": round(float(line["agreement_with_reference_q05"]), 4),
                     "top10_with_reference": round(float(line["top10_with_reference"]), 3),
                     "agreement_two_estimates": round(float(line["agreement_two_estimates"]), 4),
                     "agreement_two_estimates_low": round(float(line["agreement_two_estimates_low"]), 4),
                     "agreement_two_estimates_high": round(float(line["agreement_two_estimates_high"]), 4),
                     "top10_two_estimates": round(float(line["top10_two_estimates"]), 3)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out_dir", default=os.path.join(RESULTS, "budget_c96"))
    args = parser.parse_args()

    # The 96 kB trees: every file of results/budget_c96 that is named as its checkpoint.
    trees = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(RESULTS, "budget_c96", "b*_f*_s*.csv")))
    trees.sort(key=lambda name: tuple(int(v) for v in re.match(r"b\d+_f(\d+)_s(\d+)", name).groups()))
    label_of = {name: "96 kB tree, fold {}, seed {}".format(*re.match(r"b\d+_f(\d+)_s(\d+)", name).groups()) for name in trees}
    first_seed = [name for name in trees if name.endswith("_s0")]

    # The trees of the supplement, fold 0, first seed: (label, folder suffix, file name, comparison file).
    others = [(f"main model, {b} bit", "_h64x32", f"b{b}", f"compare_main_b{b}") for b in (32, 8, 4, 2, 1)]
    others += [(f"wide tree, {b} bit", "", f"b{b}", f"compare_wide_b{b}") for b in (32, 8, 4, 2, 1)]
    others += [("179 kB tree, 4/2/4 bit", "_c192", "b4_f0_s0", "compare_c192_b4")]

    stability, cheap = [], []
    for label, tag, name, compare in others:
        stability.append(stability_row(label, read_json(f"robustness_sim{tag}", f"{name}.json"), read_json(f"robustness{tag}", f"{name}.json")))
        cheap += cheap_rows(label, read_json(f"cheap{tag}", f"{name}.json"), read_csv("budget_c96", f"{compare}.csv"))
    cheap += cheap_rows("32-bit counterpart of the 96 kB tree, fold 0, seed 0", None, read_csv("budget_c96", "compare_c96_b32.csv"))
    ours_stability, ours_cheap = {}, {}
    for name in trees:
        ours_stability[name] = stability_row(label_of[name], read_json("robustness_sim_c96", f"{name}.json"), read_json("robustness_c96", f"{name}.json"))
        ours_cheap[name] = cheap_rows(label_of[name], read_json("cheap_c96", f"{name}.json"), read_csv("budget_c96", f"{name}.csv"))
        stability.append(ours_stability[name])
        cheap += ours_cheap[name]
    if len(first_seed) > 1:
        label = f"96 kB tree, mean of {len(first_seed)} folds, seed 0"
        stability.append(mean_row([ours_stability[name] for name in first_seed], label))
        for group in zip(*[ours_cheap[name] for name in first_seed]):
            assert len({(row["source"], row["attribution"], row["reads"] > 500) for row in group}) == 1
            cheap.append(mean_row(list(group), label, keep=("source", "attribution")))

    os.makedirs(args.out_dir, exist_ok=True)
    write(os.path.join(args.out_dir, "stability.csv"), stability)
    write(os.path.join(args.out_dir, "cheap.csv"), cheap)


if __name__ == "__main__":
    main()
