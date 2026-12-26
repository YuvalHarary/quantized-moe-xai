#!/usr/bin/env python3
"""
What the log-probability adds to the cost of an explanation (a recount; Table 2 of the paper is unchanged).

An explanation attributes the log-probability of a species, the sum of the log-probabilities of one class at the three
networks on its path (src/explain.py, PathScorer). Each evaluation therefore ends with a log-softmax over all classes
of the root, of the family network of the genome type and of the species network of the family. The energy model
(src/energy_model.py) counts one cycle per class, the running maximum of a classification, and nothing for the
log-softmax.

This script counts the classes that enter a log-softmax in one evaluation, from the tree of src/tree.py, and adds an
assumed cost per class to the incremental evaluation of src/explain_cost.py (the 4-bit main model) and of
src/onchip_explain_cost.py (the best tree within 96 kB on each fold, and the composition of fold 0). A classification
keeps the running maximum and does not change, so the number of classifications that an explanation equals grows with
the cost of the evaluation.

Classes per evaluation, three counts:

  explained reads   the mean over the reads explained in the paper, eight of each species (src/explain.py)
  energy model      the 5, 5.6 and 10.6 classes that src/energy_model.py assumes for a read
  largest path      the path with the most classes

The assumed cost is added to the one cycle per class already counted. The logarithm of the sum, once per network, and
the scaling of the scores by the learned scalar of the network are not counted.

Needs only the CSV files and src/energy_model.py; no GPU.

    python src/logsoftmax_cost.py --out results/logsoftmax_cost.csv
"""

import argparse
import csv
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from compose_budgets import DEFAULT_DIR, best                              # noqa: E402
from energy_model import COST, PJ_PER_CYCLE, PRESENT_KMERS, cycles_of, read_operations  # noqa: E402
from explain_cost import LEVEL_CLASSES, incremental_cycles                 # noqa: E402
from onchip_explain_cost import network_cycles                             # noqa: E402
from onchip_tree_folds import INDEX, LEVELS, MANIFEST, specimens, tree_shape  # noqa: E402

PERMUTATIONS = 128


def path_classes(index, manifest):
    """Per species: classes of the root, of its family network and of its species network."""
    families, species, where = {}, {}, {}
    for gtype, family, name, _ in specimens(index, manifest):
        families.setdefault(gtype, set()).add(family)
        species.setdefault(family, set()).add(name)
        where[name] = (gtype, family)
    return {name: (len(families), len(families[gtype]), len(species[family])) for name, (gtype, family) in where.items()}


def main():
    # src/energy_model.py now counts the log-probability at 10 cycles per class; this recount starts from the cost
    # without it and adds each assumed cost in turn.
    COST["logprob"] = 0.0
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default=DEFAULT_DIR, help="folder with f0.csv to f4.csv from compose_tree.py")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--budget", type=float, default=96, help="weights of the on-chip tree, in kB")
    parser.add_argument("--costs", default="0,5,10,20", help="assumed cycles per class of a log-softmax")
    parser.add_argument("--index", default=INDEX)
    parser.add_argument("--manifest", default=MANIFEST)
    parser.add_argument("--out", default=None, help="write the table as CSV")
    args = parser.parse_args()

    paths = path_classes(args.index, args.manifest)
    shape = tree_shape(args.index, args.manifest)
    explained = [statistics.mean(p[level] for p in paths.values()) for level in range(3)]
    largest = max(paths.values(), key=sum)
    counts = {"explained reads": explained, "energy model": list(LEVEL_CLASSES[234]), "largest path": list(largest)}
    print(f"{len(paths)} species; networks: 1 root, {len(shape[1])} family, {len(shape[2])} species")
    for name, c in counts.items():
        print(f"  classes per evaluation, {name:<16} root {c[0]:g}, family {c[1]:.2f}, species {c[2]:.2f}, total {sum(c):.2f}")
    print(f"  smallest path {sum(min(paths.values(), key=sum))} classes, largest {sum(largest)}")

    classes = LEVEL_CLASSES[234]
    designs = {}
    main_read = cycles_of(read_operations([64, 32], 0, 4, classes, [1, 1, 1]), 4)
    designs["main model, 4 bit"] = (main_read, incremental_cycles([64, 32], 4, classes, [1, 1, 1]))
    trees = []
    for fold in args.folds.split(","):
        with open(os.path.join(args.dir, f"f{fold}.csv"), newline="") as handle:
            trees.append(best(list(csv.DictReader(handle)), args.budget))

    def tree_cycles(tree):
        per_network = [network_cycles(tree[level], c) for level, c in zip(LEVELS, classes)]
        return COST["encode"] + sum(full for full, _ in per_network), sum(inc for _, inc in per_network)

    per_fold = [tree_cycles(tree) for tree in trees]
    designs[f"on-chip tree, mean of {len(trees)} folds"] = (statistics.mean(r for r, _ in per_fold),
                                                           statistics.mean(e for _, e in per_fold))
    designs["on-chip tree, composition of fold %s (%s)" % (args.folds.split(",")[0], " / ".join(trees[0][level] for level in LEVELS))] = per_fold[0]

    evaluations = PERMUTATIONS * PRESENT_KMERS + 2
    rows = []
    for design, (read, evaluation) in designs.items():
        for name, c in counts.items():
            for cost in (float(v) for v in args.costs.split(",")):
                added = sum(c) * cost
                rows.append({"design": design, "classes_counted": name, "classes_root": round(c[0], 3),
                             "classes_family": round(c[1], 3), "classes_species": round(c[2], 3),
                             "classes_per_evaluation": round(sum(c), 3), "cycles_per_class": cost,
                             "cycles_per_read": round(read, 1), "cycles_per_evaluation_table2": round(evaluation, 1),
                             "added_cycles_per_evaluation": round(added, 1),
                             "cycles_per_evaluation": round(evaluation + added, 1),
                             "increase_percent": round(100 * added / evaluation, 2),
                             f"millijoule_explanation_{PERMUTATIONS}": round(evaluations * (evaluation + added) * PJ_PER_CYCLE * 1e-9, 4),
                             f"classifications_per_explanation_{PERMUTATIONS}": round(evaluations * (evaluation + added) / read, 1)})

    print(f"{'design':<58} {'cycles/class':>12} {'added':>6} {'cycles/eval':>11} {'+%':>6} {'mJ':>6} {'classifications':>15}")
    for r in rows:
        if r["classes_counted"] == "explained reads":
            print(f"{r['design']:<58} {r['cycles_per_class']:>12g} {r['added_cycles_per_evaluation']:>6.0f} "
                  f"{r['cycles_per_evaluation']:>11.0f} {r['increase_percent']:>6.1f} "
                  f"{r[f'millijoule_explanation_{PERMUTATIONS}']:>6.2f} {r[f'classifications_per_explanation_{PERMUTATIONS}']:>15.0f}")
    if args.out:
        with open(args.out, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
