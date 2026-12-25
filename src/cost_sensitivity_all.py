#!/usr/bin/env python3
"""
All cycle costs changed together, and a dearer 8-bit first layer (an addition to Table S21 of the supplement).

src/cost_sensitivity.py halves and doubles one cycle cost at a time. This script multiplies every cost of
src/energy_model.py at once (the four rows of Table 2 at all precisions, the running maximum per class and the
forming of the input) by 1.5 and by 2, and reports the quantities of Table S21 and the same for the best tree within
96 kB (src/onchip_explain_cost.py): the energy per read, the energy of an explanation with 128 permutations, and the
ratios (single networks over the main model, the 1-bit saving, classifications per explanation, on-chip tree over
main model). Energies are expected to multiply by the factor and ratios to stay as they are; the script prints every
ratio that moves.

One cost of an explanation lies outside the table of costs: at 1 bit, the incremental update of a first layer is
counted as one cycle per neuron (src/explain_cost.py, src/onchip_explain_cost.py). The columns ending in
`_update_scaled` multiply it as well.

A separate case sets the addition of a first-layer weight at 8 bits to 1.25 cycles instead of 1.00, alone and with the
8-bit multiply-accumulate at 0.50 instead of 0.40, and gives the energy per read of the main model at 8, 4 and 2 bits
and the largest difference between them.

The costs are changed in memory only; src/energy_model.py and the existing results are untouched.
Needs only src/energy_model.py and results/compose; no GPU and no data.

    python src/cost_sensitivity_all.py --out results/cost_sensitivity_all.csv
"""

import argparse
import copy
import csv
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import energy_model as em                                   # noqa: E402
import explain_cost as ec                                   # noqa: E402
import onchip_explain_cost as oc                            # noqa: E402
from compose_budgets import DEFAULT_DIR, best               # noqa: E402
from cost_sensitivity import LEVEL_CLASSES, SINGLE, single_cycles, tree_cycles  # noqa: E402

BASE = copy.deepcopy(em.COST)
PERMUTATIONS = 128
EVALUATIONS = PERMUTATIONS * em.PRESENT_KMERS + 2
LEVELS = ("root", "family", "species")


def reset():
    em.COST.clear()
    em.COST.update(copy.deepcopy(BASE))


def scale_all(factor):
    for key, value in list(em.COST.items()):
        if isinstance(value, dict):
            for bits in value:
                value[bits] *= factor
        else:
            em.COST[key] = value * factor


def onchip(trees, update_factor=1.0):
    """Mean cycles per read and per incremental evaluation of the selected trees. update_factor multiplies the one
    cycle per neuron of the 1-bit incremental update, which is not among the costs of src/energy_model.py."""
    reads, evaluations = [], []
    for tree in trees:
        read, evaluation = em.COST["encode"], 0.0
        for level, classes in zip(LEVELS, LEVEL_CLASSES):
            hidden, bits = oc.parse(tree[level])
            full, inc = oc.network_cycles(tree[level], classes)
            if bits == 1:
                inc += (hidden[0] if hidden else classes) * (update_factor - 1.0)
            read, evaluation = read + full, evaluation + inc
        reads.append(read)
        evaluations.append(evaluation)
    return statistics.mean(reads), statistics.mean(evaluations)


def measure(label, factor, trees):
    uj = em.PJ_PER_CYCLE * 1e-6
    main = {bits: tree_cycles(bits) for bits in (8, 4, 2, 1)}
    inc = ec.incremental_cycles([64, 32], 4, LEVEL_CLASSES, [1, 1, 1])
    chip_read, chip_eval = onchip(trees)
    _, chip_eval_scaled = onchip(trees, update_factor=factor)
    fold0_read, fold0_eval = onchip(trees[:1])
    row = {"case": label, "factor": factor}
    for bits in (8, 4, 2, 1):
        row[f"microjoule_main_{bits}bit"] = main[bits] * uj
    three = [main[8], main[4], main[2]]
    row["largest_difference_8_4_2bit_percent"] = 100 * (max(three) / min(three) - 1)
    row["main_8bit_over_4bit"] = main[8] / main[4]
    row["microjoule_onchip"] = chip_read * uj
    row["microjoule_onchip_fold0_composition"] = fold0_read * uj
    row["millijoule_explanation_main_4bit"] = EVALUATIONS * inc * uj * 1e-3
    row["millijoule_explanation_onchip"] = EVALUATIONS * chip_eval * uj * 1e-3
    row["millijoule_explanation_onchip_update_scaled"] = EVALUATIONS * chip_eval_scaled * uj * 1e-3
    row["millijoule_explanation_onchip_fold0_composition"] = EVALUATIONS * fold0_eval * uj * 1e-3
    for name, hidden in SINGLE.items():
        row[f"ratio_{name}"] = single_cycles(4, hidden) / main[4]
    row["saving_1bit_over_4bit"] = main[4] / main[1]
    row["classifications_per_explanation_main_4bit"] = EVALUATIONS * inc / main[4]
    row["classifications_per_explanation_onchip"] = EVALUATIONS * chip_eval / chip_read
    row["classifications_per_explanation_onchip_update_scaled"] = EVALUATIONS * chip_eval_scaled / chip_read
    row["classifications_per_explanation_onchip_fold0_composition"] = EVALUATIONS * fold0_eval / fold0_read
    row["onchip_over_main_4bit"] = chip_read / main[4]
    return row


ENERGIES = ("microjoule_main_8bit", "microjoule_main_4bit", "microjoule_main_2bit", "microjoule_main_1bit",
            "microjoule_onchip", "microjoule_onchip_fold0_composition", "millijoule_explanation_main_4bit",
            "millijoule_explanation_onchip", "millijoule_explanation_onchip_update_scaled",
            "millijoule_explanation_onchip_fold0_composition")
RATIOS = ("ratio_1744x128", "ratio_1024x128", "ratio_512x128", "saving_1bit_over_4bit",
          "classifications_per_explanation_main_4bit", "classifications_per_explanation_onchip",
          "classifications_per_explanation_onchip_update_scaled", "classifications_per_explanation_onchip_fold0_composition",
          "onchip_over_main_4bit", "main_8bit_over_4bit", "largest_difference_8_4_2bit_percent")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default=DEFAULT_DIR, help="folder with f0.csv to f4.csv from compose_tree.py")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--budget", type=float, default=96, help="weights of the on-chip tree, in kB")
    parser.add_argument("--factors", default="1.5,2", help="factors applied to all cycle costs at once")
    parser.add_argument("--out", default=os.path.join(HERE, "..", "results", "cost_sensitivity_all.csv"))
    args = parser.parse_args()

    trees = []
    for fold in args.folds.split(","):
        with open(os.path.join(args.dir, f"f{fold}.csv"), newline="") as handle:
            trees.append(best(list(csv.DictReader(handle)), args.budget))

    reset()
    rows = [measure("assumed (Table 2)", 1.0, trees)]
    for factor in (float(f) for f in args.factors.split(",")):
        reset()
        scale_all(factor)
        rows.append(measure(f"all cycle costs x {factor:g}", factor, trees))
    reset()
    em.COST["first_add"][8] = 1.25
    rows.append(measure("first-layer addition at 8 bit 1.25 instead of 1.00", 1.0, trees))
    em.COST["mac"][8] = 0.50
    rows.append(measure("first-layer addition at 8 bit 1.25 and multiply-accumulate at 8 bit 0.50", 1.0, trees))
    reset()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})

    base = rows[0]
    for row in rows:
        print(row["case"])
        print("  energy per read: main model " + ", ".join(f"{bits} bit {row[f'microjoule_main_{bits}bit']:.3f}" for bits in (8, 4, 2, 1))
              + f" uJ; on-chip tree {row['microjoule_onchip']:.3f} uJ (composition of fold 0: {row['microjoule_onchip_fold0_composition']:.3f})")
        print(f"  explanation, {PERMUTATIONS} permutations: main model {row['millijoule_explanation_main_4bit']:.2f} mJ, "
              f"on-chip tree {row['millijoule_explanation_onchip']:.3f} mJ (1-bit update scaled: "
              f"{row['millijoule_explanation_onchip_update_scaled']:.3f}; composition of fold 0: "
              f"{row['millijoule_explanation_onchip_fold0_composition']:.3f})")
        print(f"  ratios: 1744x128 {row['ratio_1744x128']:.2f}, 1024x128 {row['ratio_1024x128']:.2f}, 512x128 {row['ratio_512x128']:.2f}, "
              f"1-bit saving {row['saving_1bit_over_4bit']:.2f}, classifications per explanation main {row['classifications_per_explanation_main_4bit']:.0f}, "
              f"on-chip {row['classifications_per_explanation_onchip']:.0f} (1-bit update scaled: "
              f"{row['classifications_per_explanation_onchip_update_scaled']:.0f}), on-chip over main {row['onchip_over_main_4bit']:.3f}")
        print(f"  8, 4 and 2 bit differ by at most {row['largest_difference_8_4_2bit_percent']:.1f}%; 8 bit over 4 bit {row['main_8bit_over_4bit']:.3f}")
    for row in rows[1:1 + len(args.factors.split(","))]:
        factor = row["factor"]
        off = [k for k in ENERGIES if abs(row[k] / (base[k] * factor) - 1) > 1e-9]
        moved = [k for k in RATIOS if abs(row[k] / base[k] - 1) > 1e-9]
        print(f"{row['case']}: energies that are not {factor:g} times the assumed: "
              + (", ".join(f"{k} ({row[k] / base[k]:.4f} times)" for k in off) or "none")
              + "; ratios that change: " + (", ".join(f"{k} ({base[k]:.1f} to {row[k]:.1f})" for k in moved) or "none"))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
