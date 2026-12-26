#!/usr/bin/env python3
"""
Sensitivity of the energy ratios to the assumed cycle costs (Section 6.5 of the paper).

Each cost of Table 2 (first-layer weight addition, byte multiply-accumulate,
32-bit XNOR and bit count, requantization of a neuron) and the two costs
outside the table (running maximum per class, encoding of the read) is halved
and doubled in turn, one at a time, in src/energy_model.py. For every case the
script reports

  * the energy per read of single 4-bit networks (1744 x 128, 1024 x 128,
    512 x 128 hidden units over the 234 species) relative to the main
    model (64 x 32 tree, hard gating, 4 bits), and the largest factor by
    which any of these ratios changes against the assumed costs;
  * the saving of the 1-bit main model over the 4-bit one;
  * the energy per read of the 4-bit main model, and the number of
    classifications that one explanation with 128 permutations costs
    (incremental evaluation, src/explain_cost.py).

Result in the paper: the ratios of the 1744 x 128 and 1024 x 128 networks (13.7
and 8.4) stay between 6.9 and 17.2, the largest change is a factor of 1.3, and
the 1-bit saving (1.7) ranges from 0.9 to 3.2. The energy of the 4-bit main
model (1.41 uJ) ranges from 0.87 to 2.50 uJ, and an explanation with 128
permutations (3,400 classifications) from 2,000 to 5,500.

Needs only src/energy_model.py; no GPU and no data.

    python src/cost_sensitivity.py --out results/cost_sensitivity.csv
"""

import argparse
import copy
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import energy_model as em  # noqa: E402
import explain_cost as ec  # noqa: E402

LEVEL_CLASSES = [5, 5.6, 10.6]        # as in energy_model.main
SINGLE = {"1744x128": [1744, 128], "1024x128": [1024, 128], "512x128": [512, 128]}
BASE = copy.deepcopy(em.COST)


def tree_cycles(bits, hidden=(64, 32)):
    return em.cycles_of(em.read_operations(list(hidden), 0, bits, LEVEL_CLASSES, [1, 1, 1]), bits)


def single_cycles(bits, hidden):
    return em.cycles_of(em.network_operations(hidden, 234, bits), bits)


def explanation_ratio(permutations=128):
    """Classifications of the 4-bit main model that one explanation costs (incremental evaluation, hard gating)."""
    inc = ec.incremental_cycles([64, 32], 4, LEVEL_CLASSES, [1, 1, 1])
    return (permutations * em.PRESENT_KMERS + 2) * inc / tree_cycles(4)


def extra():
    return {"microjoule_main_4bit": round(tree_cycles(4) * em.PJ_PER_CYCLE * 1e-6, 3),
            "classifications_per_explanation_128": round(explanation_ratio())}


def cases():
    """(label, function that scales the cost in em.COST) for every cost varied on its own."""
    def scale_cell(key, bits):
        return lambda f: em.COST[key].__setitem__(bits, em.COST[key][bits] * f)

    def scale_row(key):
        return lambda f: [em.COST[key].__setitem__(b, v * f) for b, v in list(em.COST[key].items())]

    def scale_one(key):
        return lambda f: em.COST.__setitem__(key, em.COST[key] * f)

    yield "first-layer addition, 4 bit", scale_cell("first_add", 4)
    yield "first-layer addition, all precisions", scale_row("first_add")
    yield "byte multiply-accumulate, 4 bit", scale_cell("mac", 4)
    yield "byte multiply-accumulate, all precisions", scale_row("mac")
    yield "requantization of a neuron, 4 bit", scale_cell("neuron", 4)
    yield "requantization of a neuron, 1 bit", scale_cell("neuron", 1)
    yield "requantization of a neuron, all precisions", scale_row("neuron")
    yield "32-bit XNOR and bit count", scale_one("word")
    yield "running maximum per class", scale_one("class")
    yield "encoding of the read", scale_one("encode")
    yield "log-probability per class", scale_one("logprob")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=os.path.join(HERE, "..", "results", "cost_sensitivity.csv"))
    args = parser.parse_args()

    def reset():
        em.COST.clear()
        em.COST.update(copy.deepcopy(BASE))

    reset()
    base_ratio = {n: single_cycles(4, h) / tree_cycles(4) for n, h in SINGLE.items()}
    base_saving = tree_cycles(4) / tree_cycles(1)
    rows = [{"cost": "assumed (Table 2)", "factor": 1.0,
             **{f"ratio_{n}": round(r, 3) for n, r in base_ratio.items()}, "saving_1bit_over_4bit": round(base_saving, 3),
             "largest_ratio_change": 1.0, **extra()}]
    for label, apply in cases():
        for factor in (0.5, 2.0):
            reset()
            apply(factor)
            ratio = {n: single_cycles(4, h) / tree_cycles(4) for n, h in SINGLE.items()}
            saving = tree_cycles(4) / tree_cycles(1)
            change = max(max(ratio[n] / base_ratio[n], base_ratio[n] / ratio[n]) for n in SINGLE)
            rows.append({"cost": label, "factor": factor, **{f"ratio_{n}": round(r, 3) for n, r in ratio.items()},
                         "saving_1bit_over_4bit": round(saving, 3), "largest_ratio_change": round(change, 3),
                         **extra()})
    reset()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    varied = rows[1:]
    wide = [r[f"ratio_{n}"] for r in varied for n in ("1744x128", "1024x128")]
    print(f"assumed: 1744x128 {base_ratio['1744x128']:.2f}, 1024x128 {base_ratio['1024x128']:.2f}, "
          f"1-bit saving {base_saving:.2f}")
    print(f"ratios of the two widest networks over all cases: {min(wide):.2f} to {max(wide):.2f}; "
          f"largest change of a ratio: factor {max(r['largest_ratio_change'] for r in varied):.2f}; "
          f"1-bit saving: {min(r['saving_1bit_over_4bit'] for r in varied):.2f} to "
          f"{max(r['saving_1bit_over_4bit'] for r in varied):.2f}")
    print(f"4-bit main model: {rows[0]['microjoule_main_4bit']} uJ, over all cases "
          f"{min(r['microjoule_main_4bit'] for r in varied)} to {max(r['microjoule_main_4bit'] for r in varied)}; "
          f"classifications per 128-permutation explanation: {rows[0]['classifications_per_explanation_128']}, "
          f"{min(r['classifications_per_explanation_128'] for r in varied)} to "
          f"{max(r['classifications_per_explanation_128'] for r in varied)}")


if __name__ == "__main__":
    main()
