#!/usr/bin/env python3
"""
What an explanation costs on the target core under each gating regime, for
both taxonomies, and how many reads the second core can explain.

A calculation from the operation counts of src/energy_model.py, with the same
published figures of the core; nothing is simulated or measured on a chip.

A sampled Shapley attribution with P permutations evaluates the decision
P x m + 2 times (the empty read and the full read in addition to the P x m steps), m being the read's present
5-mers (130.3 on average). One
evaluation costs what the gating regime evaluates:

  hard        the three networks of the path
  adaptive    hard, with a gate widened when its margin is among the smallest
              5% (networks per read measured, src/analyse_eval.py)
  top-2       five networks
  soft, 90%   the networks on the fewest leaves that hold 90% of the soft
              probability (measured, src/path_clarity.py)
  soft        every network of the tree

Two costs of an evaluation are given. The plain one is a classification of the
full read. The incremental one uses the structure of the estimator: along a
permutation, consecutive evaluations differ in a single 5-mer, so the first
layer of every network evaluated, which dominates the cost of a read, is
updated by one weight column instead of being recomputed, and the read is not
encoded again. The later layers are recomputed in both.

The second core: while one core classifies at full rate, the other can
explain one read in  (P x m + 2) x (cost of an evaluation / cost of a
classification); the table gives that fraction.

    python src/explain_cost.py
"""

import argparse
import csv
import glob
import json
import os
import statistics

from energy_model import CLOCK_HZ, COST, PJ_PER_CYCLE, PRESENT_KMERS, cycles_of, read_operations

# Classes decided by the network a read meets at each level: genome types,
# families of its genome type, species of its family. 234 species: as in
# src/energy_model.py. 453 species: the same families, and the species per
# family averaged over the genomes of data/manifests/genome_manifest_full.csv.
LEVEL_CLASSES = {234: [5, 5.6, 10.6], 453: [5, 5.6, 27.2]}
PERMUTATIONS = (8, 32, 128, 512)


def incremental_cycles(hidden, bits, classes, networks):
    """Cycles of one evaluation when the first layers are updated by the column of the one 5-mer that
    changed (at 1 bit: one unit per first-layer neuron) and the rest is recomputed."""
    ops = read_operations(hidden, 0, bits, classes, networks)
    neurons = sum(networks) * hidden[0]
    if bits == 1:
        first_full, first_inc = ops["first_word"] * COST["word"], neurons * 1.0
    else:
        first_full, first_inc = ops["first_add"] * COST["first_add"][bits], neurons * COST["first_add"][bits]
    return cycles_of(ops, bits) - COST["encode"] - first_full + first_inc + ops["class"] * COST["logprob"]


def mean_over_folds(pattern, getter):
    values = [getter(json.load(open(path))) for path in sorted(glob.glob(pattern))]
    return statistics.mean(values) if values else None


def adaptive_networks(tag, bits, quantile_row=5):
    """Mean networks per read of margin-adaptive gating at the 5% threshold, over folds."""
    path = f"results/eval{tag}/analysis_folds/adaptive.csv"
    if not os.path.exists(path):
        return None
    by_run = {}
    with open(path) as handle:
        for row in csv.DictReader(handle):
            if int(row["bits"]) == bits:
                by_run.setdefault(row["run"], []).append(row)
    picked = [rows[quantile_row] for rows in by_run.values() if len(rows) > quantile_row]
    if not picked:
        return None
    return [1.0, 1 + statistics.mean(float(r["gate1_widened"]) for r in picked),
            1 + statistics.mean(float(r["gate2_widened"]) for r in picked)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default="results/explain_cost.csv")
    args = parser.parse_args()

    rows = []
    for tag, hidden in (("_h64x32", [64, 32]), ("_h128x64", [128, 64])):
        for species, classes in LEVEL_CLASSES.items():
            for bits in (8, 4, 2, 1):
                hard_cycles = cycles_of(read_operations(hidden, 0, bits, classes, [1, 1, 1]), bits)
                regimes = {"hard": [1, 1, 1], "top-2": [1, 2, 2], "soft": [1, 5, 24]}
                if species == 234:
                    adaptive = adaptive_networks(tag, bits)
                    if adaptive:
                        regimes["adaptive"] = adaptive
                    carried = mean_over_folds(f"results/path_clarity{tag}/b{bits}_f*_s0.json",
                                              lambda r: r["all"]["networks_for_90"])
                    if carried:
                        regimes["soft, 90%"] = [1, (carried - 1) / 2, (carried - 1) / 2]
                accuracy = None
                run = (f"results/runs/gtype-family-species_b{bits}_f0_s0{tag}.json" if species == 234
                       else f"results/scaling/gtype-family-species_b{bits}_f0_s0{tag}.json")
                if os.path.exists(run):
                    with open(run) as handle:
                        saved = json.load(handle)
                    accuracy = (saved["per_read"]["hard_leaf"], saved["per_specimen"]["hard_leaf"], saved["weight_bits"] / 8e3)
                for regime in ("hard", "adaptive", "top-2", "soft, 90%", "soft"):
                    if regime not in regimes:
                        continue
                    cycles = cycles_of(read_operations(hidden, 0, bits, classes, regimes[regime]), bits)
                    row = {"species": species, "tree": "x".join(map(str, hidden)), "bits": bits, "regime": regime,
                           "networks_per_evaluation": round(sum(regimes[regime]), 2),
                           "microjoule_per_evaluation": cycles * PJ_PER_CYCLE * 1e-6,
                           "microseconds_per_evaluation": cycles / CLOCK_HZ * 1e6}
                    inc = incremental_cycles(hidden, bits, classes, regimes[regime])
                    row["microjoule_per_incremental_evaluation"] = inc * PJ_PER_CYCLE * 1e-6
                    for p in PERMUTATIONS:
                        evaluations = p * PRESENT_KMERS + 2
                        row[f"millijoule_explanation_{p}"] = evaluations * cycles * PJ_PER_CYCLE * 1e-9
                        row[f"milliseconds_explanation_{p}"] = evaluations * cycles / CLOCK_HZ * 1e3
                        row[f"reads_classified_per_explanation_{p}"] = evaluations * cycles / hard_cycles
                        row[f"millijoule_incremental_explanation_{p}"] = evaluations * inc * PJ_PER_CYCLE * 1e-9
                        row[f"milliseconds_incremental_explanation_{p}"] = evaluations * inc / CLOCK_HZ * 1e3
                        row[f"reads_classified_per_incremental_explanation_{p}"] = evaluations * inc / hard_cycles
                    row["storage_kb"] = accuracy[2] if accuracy else ""
                    row["read_accuracy_fold0"] = accuracy[0] if accuracy else ""
                    row["specimen_accuracy_fold0"] = accuracy[1] if accuracy else ""
                    rows.append(row)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{'species':>7} {'tree':>7} {'bits':>4} {'regime':>10} {'nets':>6} {'uJ/eval':>8} {'mJ @8':>7} {'mJ @32':>7} {'mJ @512':>8} {'reads per expl. @8':>19}")
    for r in rows:
        print(f"{r['species']:>7} {r['tree']:>7} {r['bits']:>4} {r['regime']:>10} {r['networks_per_evaluation']:>6} "
              f"{r['microjoule_per_evaluation']:>8.2f} {r['millijoule_explanation_8']:>7.2f} {r['millijoule_explanation_32']:>7.2f} "
              f"{r['millijoule_explanation_512']:>8.1f} {r['reads_classified_per_explanation_8']:>19.0f}")


if __name__ == "__main__":
    main()
