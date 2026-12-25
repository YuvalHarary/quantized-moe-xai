#!/usr/bin/env python3
"""
Simulated accuracy on the species of the public sequencing runs.

src/real_reads.py reports the per-read accuracy on sequenced reads as the mean
over the runs that contain viral reads. The simulated test reads of a fold
cover all 234 species, and the runs 24 of them. This script averages the
simulated per-read accuracy of fold 0 (disparity.csv of src/analyse_eval.py,
seed 0, the checkpoints that src/real_reads.py evaluates) over the same runs:
each run contributes the simulated accuracy of its labelled species. The two
columns of the table then cover the same species with the same weights.

    python src/real_matched_simulated.py
"""

import argparse
import csv
import json
from collections import defaultdict

SIMULATED = {(64, 32): "results/eval_h64x32/analysis_f0/disparity.csv",
             (1024, 128): "results/eval/analysis_f0/disparity.csv"}


def simulated(path, seed=0):
    out = defaultdict(dict)
    with open(path) as handle:
        for row in csv.DictReader(handle):
            if int(row["seed"]) == seed:
                out[int(row["bits"])][row["species"]] = (float(row["read_accuracy"]), int(row["test_reads"]))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--real", default="results/real_reads.json")
    parser.add_argument("--out", default="results/real_matched_simulated.csv")
    args = parser.parse_args()

    with open(args.real) as handle:
        real = json.load(handle)
    species_of = {run["run"]: run["species"] for run in real["runs"]}
    tables = {hidden: simulated(path) for hidden, path in SIMULATED.items()}

    rows = []
    for tree in real["trees"]:
        hidden, bits = tuple(tree["summary"]["hidden"]), tree["summary"]["bits"]
        sim = tables[hidden][bits]
        runs = [run for run in tree["per_run"] if "viral_reads" in run]
        species = [species_of[run["run"]] for run in runs]
        sequenced = sum(run["viral_reads"]["species_accuracy"] for run in runs) / len(runs)
        matched = sum(sim[name][0] for name in species) / len(species)
        reads = sum(count for _, count in sim.values())
        rows.append({"hidden": "x".join(map(str, hidden)), "bits": bits, "runs": len(runs),
                     "species": len(set(species)),
                     "simulated_all_species": round(100 * sum(acc * count for acc, count in sim.values()) / reads, 2),
                     "simulated_same_species": round(100 * matched, 2),
                     "sequenced": round(100 * sequenced, 2),
                     "difference": round(100 * (matched - sequenced), 2)})

    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
