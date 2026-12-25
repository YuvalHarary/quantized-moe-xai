#!/usr/bin/env python3
"""
Agreement of explanations by the containment of the explained read's genome.

The folds separate genomes, not lineages (src/containment.py): most test genomes have a same-species relative in
another fold that contains at least half of their 21-mers. Here the reads that the models explain are split by that
containment (strata: below 0.5, 0.5 to below 0.99, 0.99 and above), and for each stratum the agreement is computed as in
src/agreement_models.py: the agreement of two models of the first precision (retraining baseline), of a model of each
precision (cross pairs), the difference and its 95% percentile interval over species (the clusters) and models. Both
baselines are given: the retraining baseline and the baseline matched in precision.

    python src/agreement_strata.py results/attribution_h64x32/b{32,4}_f0_s*_p0.npz --label "fold 0, 512 permutations" \
        --out results/agreement_strata.csv
"""

import argparse
import csv
import os

import numpy as np

from agreement_core import PairTables, Statistic, bootstrap, load_arms


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="+")
    parser.add_argument("--arm_a", type=int, default=32)
    parser.add_argument("--arm_b", type=int, default=4)
    parser.add_argument("--any_perm_seed", action="store_true")
    parser.add_argument("--containment", default="results/containment.csv")
    parser.add_argument("--index", default="data/encoded/index.csv", help="specimen index of the encoded reads")
    parser.add_argument("--cuts", type=float, nargs="+", default=[0.5, 0.99])
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument("--label", default="")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    A, B = load_arms(args.files, args.arm_a, args.arm_b, args.any_perm_seed)
    tables = PairTables(A, B, matched=True)
    specimen = np.load(args.files[0])["specimen"]
    with open(args.index, newline="") as handle:
        accession = [row["accession"] for row in csv.DictReader(handle)]
    with open(args.containment, newline="") as handle:
        contain = {row["accession"]: float(row["containment"]) for row in csv.DictReader(handle)}
    genome = np.array([accession[s] for s in specimen])
    c = np.array([contain[g] for g in genome])

    cuts = list(args.cuts)
    strata = [("all reads", np.ones(len(c), bool))]
    edges = [-np.inf] + cuts + [np.inf]
    for low, high in zip(edges[:-1], edges[1:]):
        name = f"below {high:g}" if low == -np.inf else (f"{low:g} and above" if high == np.inf else f"{low:g} to below {high:g}")
        strata.append((name, (c >= low) & (c < high)))

    nc, na, nb = tables.nc, tables.na, tables.nb
    ones, all_a, all_b = np.ones(nc), np.arange(na), np.arange(nb)
    rows = []
    for name, mask in strata:
        sums = tables.sums(mask)
        clusters = len(set(tables.cluster_of[mask]))
        for baseline in ("retraining", "matched"):
            stat = Statistic(tables, sums, matched=(baseline == "matched"))
            base_a, base_b, cross = stat.parts(ones, all_a, all_b)
            theta, base = stat(ones, all_a, all_b)
            boot = bootstrap(stat, nc, all_a, all_b, args.draws)
            low, high = np.nanpercentile(boot["both"], [2.5, 97.5])
            rows.append({"label": args.label, "stratum": name, "baseline": baseline, "reads": int(mask.sum()),
                         "genomes": len(set(genome[mask])), "species": clusters,
                         "agreement_first_precision": round(float(base_a), 4),
                         "agreement_second_precision": round(float(base_b), 4) if baseline == "matched" else "",
                         "agreement_cross": round(float(cross), 4), "baseline_value": round(float(base), 4),
                         "difference": round(float(theta), 4), "low": round(float(low), 4), "high": round(float(high), 4)})
            print(f"{args.label} [{name}, {baseline}]: {int(mask.sum())} reads, {len(set(genome[mask]))} genomes; "
                  f"baseline {base:.3f}, cross {cross:.3f}, difference {theta:+.4f} ({low:+.4f}, {high:+.4f})")
    exists = os.path.exists(args.out)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
