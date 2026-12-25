#!/usr/bin/env python3
"""
Intervals for the difference between the agreement of two precisions and a baseline that count the models by leaving
one seed out (the models of Section 7.3 are seven per precision).

src/agreement_models.py resamples species and models with a percentile bootstrap; with seven models that interval is
too narrow for the mean of a few models. Here the statistic (cross-pair agreement minus baseline) is recomputed with the
models of one seed removed from both precisions, for every seed:

  leave-one-seed-out  the difference and its percentile interval (agreement_models.py, models of one seed removed)
  jackknife           standard error over the models, sqrt((n-1)/n * sum of squared deviations of the n leave-one-out
                      differences), reads fixed
  species             standard deviation of the bootstrap over species, models fixed
  Student             difference +- t(n-1) * sqrt(jackknife^2 + species^2), a conservative degrees of freedom

Both baselines are computed: the retraining baseline (two models of the first precision) and the baseline matched in
precision (the geometric mean of the agreements of two models of each precision).

    python src/agreement_jackknife.py results/attribution_h64x32/b{32,4}_f1_s*_p0.npz --label "fold 1, 512 permutations" \
        --out results/agreement_budget/agreement_jackknife.csv
"""

import argparse
import csv
import os

import numpy as np

from agreement_core import PairTables, Statistic, bootstrap, load_arms

T975 = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}   # t(0.975, df)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="+")
    parser.add_argument("--arm_a", type=int, default=32)
    parser.add_argument("--arm_b", type=int, default=4)
    parser.add_argument("--any_perm_seed", action="store_true")
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument("--label", default="")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    A, B = load_arms(args.files, args.arm_a, args.arm_b, args.any_perm_seed)
    tables = PairTables(A, B, matched=True)
    sums = tables.sums()
    nc, na, nb = tables.nc, tables.na, tables.nb
    ones, all_a, all_b = np.ones(nc), np.arange(na), np.arange(nb)
    seeds = sorted(set(tables.seeds_a) & set(tables.seeds_b))

    rows = []
    for baseline in ("retraining", "matched"):
        stat = Statistic(tables, sums, matched=(baseline == "matched"))
        theta, base = stat(ones, all_a, all_b)
        boot = bootstrap(stat, nc, all_a, all_b, args.draws)
        low, high = np.percentile(boot["both"], [2.5, 97.5])
        se_species = float(np.std(boot["clusters"], ddof=1))
        loo = []
        for s in seeds:
            keep_a = np.array([i for i in range(na) if tables.seeds_a[i] != s])
            keep_b = np.array([i for i in range(nb) if tables.seeds_b[i] != s])
            point = stat(ones, keep_a, keep_b)[0]
            b = bootstrap(stat, nc, keep_a, keep_b, args.draws)
            lo, hi = np.percentile(b["both"], [2.5, 97.5])
            loo.append((s, point, float(lo), float(hi)))
        points = np.array([x[1] for x in loo])
        n = len(points)
        se_models = float(np.sqrt((n - 1) / n * np.sum((points - points.mean()) ** 2)))
        se = float(np.hypot(se_models, se_species))
        t = T975[n - 1]
        rows.append({
            "label": args.label, "baseline": baseline, "models": n, "species": nc,
            "baseline_value": round(float(base), 4), "difference": round(float(theta), 4),
            "bootstrap_low": round(float(low), 4), "bootstrap_high": round(float(high), 4),
            "leave_one_out_min": round(float(points.min()), 4), "leave_one_out_max": round(float(points.max()), 4),
            "leave_one_out_lowest_lower_limit": round(min(x[2] for x in loo), 4),
            "leave_one_out_highest_upper_limit": round(max(x[3] for x in loo), 4),
            "leave_one_out_seed_of_lowest": loo[int(np.argmin([x[2] for x in loo]))][0],
            "se_models_jackknife": round(se_models, 4), "se_species_bootstrap": round(se_species, 4),
            "se_combined": round(se, 4), "t": t,
            "student_low": round(float(theta - t * se), 4), "student_high": round(float(theta + t * se), 4),
            "student_width_over_bootstrap_width": round(float(2 * t * se / (high - low)), 2)})
        print(f"{args.label} [{baseline}]: difference {theta:+.4f} bootstrap ({low:+.4f}, {high:+.4f}); leave-one-out "
              f"{points.min():+.4f} to {points.max():+.4f}, lowest lower limit {min(x[2] for x in loo):+.4f}; "
              f"SE models {se_models:.4f}, species {se_species:.4f}; Student ({theta - t * se:+.4f}, {theta + t * se:+.4f})")
    exists = os.path.exists(args.out)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
