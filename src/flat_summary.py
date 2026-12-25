#!/usr/bin/env python3
"""
Single networks against the tree: accuracy and energy per specimen.

From results/flat_long/vote.csv (src/flat_vote.py: single 4-bit networks trained with 1, 5 and 10 times the
steps of the tree) and results/reads_per_specimen_h64x32.csv (the tree), averaged over the folds both were
trained on, this reports for each model its per-read accuracy, its per-specimen accuracy with all reads, and the
energy per specimen needed to reach a given per-specimen accuracy: the smallest number of reads whose vote reaches
the accuracy (log-linear interpolation between the numbers of reads tried), times the energy per read.

    python src/flat_summary.py --out results/flat_long/summary.csv
"""
import argparse
import csv
import collections

import numpy as np

import energy_model as em

TARGETS = (95.0, 97.0, 97.5)
TREE_UJ = 1.41


def reads_for(curve, target):
    ns = sorted(curve)
    for a, b in zip(ns[:-1], ns[1:]):
        if curve[a] < target <= curve[b]:
            f = (target - curve[a]) / (curve[b] - curve[a])
            return float(np.exp(np.log(a) + f * (np.log(b) - np.log(a))))
    return float(ns[0]) if curve[ns[0]] >= target else float("nan")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    curves = collections.defaultdict(lambda: collections.defaultdict(list))
    read_acc = collections.defaultdict(list)
    meta = {}
    for r in csv.DictReader(open("results/flat_long/vote.csv")):
        if int(r["fold"]) not in args.folds:
            continue
        mult = int(r["steps"]) // 9000
        key = (r["hidden"], mult)
        curves[key][int(r["reads"])].append(100 * float(r["specimen_accuracy"]))
        read_acc[key].append(100 * float(r["read_accuracy"]))
    tree = collections.defaultdict(list)
    tree_read = []
    for r in csv.DictReader(open("results/reads_per_specimen_h64x32.csv")):
        if r["bits"] == "4" and r["seed"] == "0" and int(r["fold"]) in args.folds:
            tree[int(r["reads"])].append(100 * float(r["specimen_accuracy"]))
    import json
    for fold in args.folds:
        with open(f"results/runs/gtype-family-species_b4_f{fold}_s0_h64x32.json") as handle:
            tree_read.append(100 * json.load(handle)["per_read"]["hard_leaf"])
    models = [("tree 64x32 (30 networks)", {n: float(np.mean(v)) for n, v in tree.items()}, TREE_UJ, float(np.mean(tree_read)), "1")]
    for (hidden, mult), c in sorted(curves.items(), key=lambda kv: (-int(kv[0][0].split("x")[0]), kv[0][1])):
        h = [int(x) for x in hidden.split("x")]
        uj = em.cycles_of(em.network_operations(h, 234, 4), 4) * em.PJ_PER_CYCLE * 1e-6
        models.append((f"single {hidden}", {n: float(np.mean(v)) for n, v in c.items()}, uj, float(np.mean(read_acc[(hidden, mult)])), f"{mult}x"))
    rows = []
    for name, curve, uj, ra, steps in models:
        row = {"model": name, "steps": steps, "uJ_per_read": round(uj, 2), "read_accuracy": ra,
               "specimen_accuracy_all_reads": curve[max(curve)], "folds": len(args.folds)}
        for t in TARGETS:
            n = reads_for(curve, t)
            row[f"reads_for_{t}"] = n
            row[f"mJ_per_specimen_{t}"] = n * uj / 1000
        rows.append(row)
    base = rows[0]
    for row in rows:
        for t in TARGETS:
            row[f"energy_ratio_{t}"] = row[f"mJ_per_specimen_{t}"] / base[f"mJ_per_specimen_{t}"]
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['model']:26s} {row['steps']:>3s} {row['uJ_per_read']:6.2f} uJ  read {row['read_accuracy']:5.1f}  specimen(all) {row['specimen_accuracy_all_reads']:5.2f}  " +
              "  ".join(f"@{t}: {row[f'reads_for_{t}']:6.1f} reads {row[f'mJ_per_specimen_{t}']:6.3f} mJ x{row[f'energy_ratio_{t}']:.1f}" for t in TARGETS))


if __name__ == "__main__":
    main()
