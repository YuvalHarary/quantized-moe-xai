#!/usr/bin/env python3
"""
What an explanation costs for the tree that fits the 96 kB data memory of the chip (Section 8.1, Table 6).

A calculation from the operation counts of src/energy_model.py, as in src/explain_cost.py, for the
best mixed tree within the budget on each fold (the choice of src/compose_budgets.py). One evaluation
of the three networks on the path is counted with incremental evaluation: the first layer of each
network is updated by the weight column of the one 5-mer that changed, and the later layers are
recomputed. A linear network has only this layer. An explanation with P permutations evaluates the
path P x m + 2 times, m being the present 5-mers of a read (130.3 on average).

    python src/onchip_explain_cost.py --out results/onchip_explain_cost.csv
"""

import argparse
import csv
import os
import statistics

from compose_budgets import DEFAULT_DIR, best
from energy_model import COST, PJ_PER_CYCLE, PRESENT_KMERS, cycles_of, network_operations
from explain_cost import LEVEL_CLASSES

PERMUTATIONS = (8, 32, 128)


def parse(tag):
    """'64x32@2' -> ([64, 32], 2); 'linear@4' -> ([], 4)."""
    size, bits = tag.split("@")
    return ([] if size == "linear" else [int(v) for v in size.split("x")]), int(bits)


def network_cycles(tag, classes):
    """Cycles of one network on a full read, and on one incremental evaluation."""
    hidden, bits = parse(tag)
    ops = network_operations(hidden, classes, bits)
    full = cycles_of(ops, bits) - COST["encode"]
    first_width = hidden[0] if hidden else classes
    if bits == 1:
        first_full, first_inc = ops["first_word"] * COST["word"], first_width * 1.0
    else:
        first_full, first_inc = ops["first_add"] * COST["first_add"][bits], first_width * COST["first_add"][bits]
    return full, full - first_full + first_inc + ops["class"] * COST["logprob"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default=DEFAULT_DIR, help="folder with f0.csv to f4.csv from compose_tree.py")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--budget", type=float, default=96, help="weights, in kB")
    parser.add_argument("--out", default=None, help="write the table as CSV")
    args = parser.parse_args()

    classes = LEVEL_CLASSES[234]
    rows = []
    for fold in (int(f) for f in args.folds.split(",")):
        with open(os.path.join(args.dir, f"f{fold}.csv")) as handle:
            tree = best(list(csv.DictReader(handle)), args.budget)
        tags = [tree["root"], tree["family"], tree["species"]]
        per_network = [network_cycles(tag, c) for tag, c in zip(tags, classes)]
        read = COST["encode"] + sum(full for full, _ in per_network)
        evaluation = sum(inc for _, inc in per_network)
        assert abs(read - float(tree["cycles"])) < 1, (read, tree["cycles"])
        rows.append({"fold": fold, "root": tags[0], "family": tags[1], "species": tags[2],
                     "storage_kb": float(tree["storage_kb"]), "cycles_per_read": read,
                     "cycles_per_incremental_evaluation": evaluation})

    read = statistics.mean(r["cycles_per_read"] for r in rows)
    evaluation = statistics.mean(r["cycles_per_incremental_evaluation"] for r in rows)
    summary = {"fold": "mean", "root": "", "family": "", "species": "",
               "storage_kb": statistics.mean(r["storage_kb"] for r in rows), "cycles_per_read": read,
               "cycles_per_incremental_evaluation": evaluation}
    for row in rows + [summary]:
        for p in PERMUTATIONS:
            cycles = (p * PRESENT_KMERS + 2) * row["cycles_per_incremental_evaluation"]
            row[f"millijoule_explanation_{p}"] = cycles * PJ_PER_CYCLE * 1e-9
            row[f"milliseconds_300mhz_{p}"] = cycles / 300e6 * 1e3
            row[f"milliseconds_850mhz_{p}"] = cycles / 850e6 * 1e3
            row[f"reads_classified_per_explanation_{p}"] = cycles / row["cycles_per_read"]

    print(f"best mixed tree within {args.budget:g} kB: {read:,.0f} cycles per read, "
          f"{evaluation:,.0f} per incremental evaluation (mean over {len(rows)} folds)")
    for p in PERMUTATIONS:
        print(f"  {p:4d} permutations: {summary[f'millijoule_explanation_{p}']:.3f} mJ, "
              f"{summary[f'milliseconds_300mhz_{p}']:.1f} ms at 300 MHz, "
              f"{summary[f'milliseconds_850mhz_{p}']:.1f} ms at 850 MHz, "
              f"{summary[f'reads_classified_per_explanation_{p}']:,.0f} classifications")
    if args.out:
        with open(args.out, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary))
            writer.writeheader()
            for row in rows + [summary]:
                writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
        print("wrote", args.out)


if __name__ == "__main__":
    main()
