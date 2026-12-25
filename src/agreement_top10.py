#!/usr/bin/env python3
"""
The overlap of the 10 highest-ranked 5-mers in the design of the agreement intervals (Table 5 of the paper).

Table 4 of the paper gives the overlap from three models per precision on fold 0, without an interval
(src/analyse_attribution.py, results/attribution_h64x32/analysis_f0/agreement.csv). Here it is computed for the
models and reads of Table 5, with the bootstrap of src/agreement_models.py (src/agreement_core.py): 4,000 draws
of the species and of the trained models, pairs formed from the drawn models, a model never paired with itself
or with the model of the other precision that has its seed.

Overlap of a read for two models, as in src/analyse_attribution.py: over the 5-mers that have a non-zero
attribution at some level of the tree in either model, each model's 10 5-mers with the largest signed
attribution of the whole path (sum over the three levels; positive supports the explained species) are taken,
and the overlap is the number of 5-mers in both sets. Reads with fewer than 12 such 5-mers are left out. The
values written are numbers of 5-mers out of 10, as in Table 4 (the analysis file holds the share, a tenth of it).

Three measures are written, each as a difference from the retraining baseline (two models of the first
precision) and from the baseline matched in precision (geometric mean of the same-precision values):

  top10         the overlap above (signed attribution), the one of the paper
  top10_abs     the same with the 10 largest absolute attributions, for comparison only
  spearman      the agreement of Table 5 from the same pair tables, as a check against results/agreement_models.csv
                and results/agreement_budget/agreement_models_matched.csv

The mean overlap expected by chance, 100 / (number of 5-mers of the read), is written with every row.

    python src/agreement_top10.py --dir results/attribution_h64x32 --out results/agreement_top10.csv
"""

import argparse
import csv
import itertools
import os

import numpy as np

from agreement_core import PairTables, Statistic, bootstrap
from agreement_models import load
from analyse_attribution import spearman

TOP_K = 10
MEASURES = ("top10", "top10_abs", "spearman")
T975 = {6: 2.447}                                                           # t(0.975, 6), as in src/agreement_jackknife.py


def load_record(path):
    record = load(path)                                                      # phi: whole path, [reads, 1024]
    record["any_level"] = (np.load(path, allow_pickle=False)["phi"] != 0).any(2)
    record["name"] = os.path.basename(path)[:-4]
    return record


_cache = {}


def pair_measures(a, b):
    """Per read: overlap of the 10 largest signed and of the 10 largest absolute attributions, the rank correlation
    of agreement_models.pair_rho, and the number of 5-mers compared (NaN where the read has fewer than 12)."""
    key = (a["name"], b["name"])
    if key not in _cache:
        reads = len(a["phi"])
        out = {m: np.full(reads, np.nan) for m in MEASURES + ("present",)}
        present_levels = a["any_level"] | b["any_level"]                     # the 5-mers of analyse_attribution.agreement
        present_path = (a["phi"] != 0) | (b["phi"] != 0)                     # the 5-mers of agreement_models.pair_rho
        for i in range(reads):
            p = present_levels[i]
            if p.sum() >= TOP_K + 2:
                x, y = a["phi"][i, p], b["phi"][i, p]
                out["top10"][i] = len(set(np.argsort(-x)[:TOP_K]) & set(np.argsort(-y)[:TOP_K]))
                out["top10_abs"][i] = len(set(np.argsort(-np.abs(x))[:TOP_K]) & set(np.argsort(-np.abs(y))[:TOP_K]))
                out["present"][i] = p.sum()
            q = present_path[i]
            if q.sum() >= 12:
                out["spearman"][i] = spearman(a["phi"][i, q], b["phi"][i, q])
        _cache[key] = out
    return _cache[key]


class Tables(PairTables):
    """PairTables of agreement_core with another measure per read in place of the rank correlation."""

    def __init__(self, A, B, measure):
        self.matched = True
        self.seeds_a = np.array([r["meta"]["seed"] for r in A])
        self.seeds_b = np.array([r["meta"]["seed"] for r in B])
        self.na, self.nb = len(A), len(B)
        self.cluster_ids, self.cluster_of = np.unique(A[0]["cluster"], return_inverse=True)
        self.nc = len(self.cluster_ids)
        self.rho_a = {(i, j): pair_measures(A[i], A[j])[measure] for i, j in itertools.combinations(range(self.na), 2)}
        self.rho_b = {(i, j): pair_measures(B[i], B[j])[measure] for i, j in itertools.combinations(range(self.nb), 2)}
        self.rho_x = {(i, j): pair_measures(A[i], B[j])[measure] for i in range(self.na) for j in range(self.nb)
                      if self.seeds_a[i] != self.seeds_b[j]}


def pair_means(table):
    return np.array([np.nanmean(v) for v in table.values()])


def rows_for(A, B, fold, bits, measure, draws, label):
    tables = Tables(A, B, measure)
    sums = tables.sums()
    nc, na, nb = tables.nc, tables.na, tables.nb
    ones, all_a, all_b = np.ones(nc), np.arange(na), np.arange(nb)
    chance = float(np.nanmean([np.nanmean(TOP_K * TOP_K / pair_measures(A[i], B[j])["present"]) for (i, j) in tables.rho_x]))
    ma, mb, mx = pair_means(tables.rho_a), pair_means(tables.rho_b), pair_means(tables.rho_x)
    used = [int((~np.isnan(v)).sum()) for t in (tables.rho_a, tables.rho_b, tables.rho_x) for v in t.values()]
    rows = []
    for baseline in ("retraining", "matched"):
        stat = Statistic(tables, sums, matched=(baseline == "matched"))
        base_a, base_b, cross = Statistic(tables, sums, matched=True).parts(ones, all_a, all_b)
        theta, base = stat(ones, all_a, all_b)
        boot = bootstrap(stat, nc, all_a, all_b, draws)
        row = {"label": label, "fold": fold, "measure": measure, "baseline": baseline, "arm_a": 32, "arm_b": bits,
               "models_a": na, "models_b": nb, "species": nc, "reads": len(A[0]["phi"]),
               "reads_used_min": min(used), "reads_used_max": max(used),
               "pairs_a": len(tables.rho_a), "pairs_b": len(tables.rho_b), "pairs_cross": len(tables.rho_x),
               "value_a_a": base_a, "value_b_b": base_b, "value_a_b": cross,
               "pair_min_a_a": ma.min(), "pair_max_a_a": ma.max(), "pair_min_a_b": mx.min(), "pair_max_a_b": mx.max(),
               "pair_min_b_b": mb.min(), "pair_max_b_b": mb.max(),
               "baseline_value": base, "difference": theta, "ratio_to_baseline": cross / base,
               "draws": draws, "draws_with_models": len(boot["both"])}
        for key in ("clusters", "models", "both"):
            row[f"{key}_low"], row[f"{key}_high"] = (float(v) for v in np.percentile(boot[key], [2.5, 97.5]))
        # Student interval with the models counted by leaving one seed out (src/agreement_jackknife.py); seven models only
        seeds = sorted(set(tables.seeds_a) & set(tables.seeds_b))
        row.update({"se_models_jackknife": "", "se_species_bootstrap": float(np.std(boot["clusters"], ddof=1)),
                    "student_low": "", "student_high": "", "leave_one_out_lowest_lower_limit": "",
                    "leave_one_out_highest_upper_limit": ""})
        if na == nb == len(seeds) == 7:
            points, limits = [], []
            for s in seeds:
                keep_a = np.array([i for i in range(na) if tables.seeds_a[i] != s])
                keep_b = np.array([i for i in range(nb) if tables.seeds_b[i] != s])
                points.append(stat(ones, keep_a, keep_b)[0])
                limits.append(np.percentile(bootstrap(stat, nc, keep_a, keep_b, draws)["both"], [2.5, 97.5]))
            points, n = np.array(points), len(points)
            se_models = float(np.sqrt((n - 1) / n * np.sum((points - points.mean()) ** 2)))
            se = float(np.hypot(se_models, row["se_species_bootstrap"]))
            row.update({"se_models_jackknife": se_models, "student_low": theta - T975[n - 1] * se,
                        "student_high": theta + T975[n - 1] * se,
                        "leave_one_out_lowest_lower_limit": float(min(l[0] for l in limits)),
                        "leave_one_out_highest_upper_limit": float(max(l[1] for l in limits))})
        row["chance"] = chance if measure.startswith("top10") else ""
        rows.append({k: (round(float(v), 5) if isinstance(v, (float, np.floating)) else v) for k, v in row.items()})
        print(f"{label} [{measure}, {baseline}]: {na}x{nb} models, a-a {base_a:.4f}, b-b {base_b:.4f}, a-b {cross:.4f}; "
              f"baseline {base:.4f}, difference {theta:+.4f} ({row['both_low']:+.4f}, {row['both_high']:+.4f})"
              + (f"; Student ({row['student_low']:+.4f}, {row['student_high']:+.4f})" if row["student_low"] != "" else ""),
              flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dir", default="results/attribution_h64x32")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    rows = []
    for fold in args.folds:
        records = {}
        for name in sorted(os.listdir(args.dir)):
            if name.endswith("_p0.npz") and f"_f{fold}_" in name:
                r = load_record(os.path.join(args.dir, name))
                assert r["meta"]["perm_seed"] == 0 and r["meta"]["fold"] == fold
                records.setdefault(r["meta"]["bits"], []).append(r)
        for bits in records:
            records[bits].sort(key=lambda r: r["meta"]["seed"])
        every = [r for rs in records.values() for r in rs]
        assert all(np.array_equal(every[0]["read_index"], r["read_index"]) for r in every), "different reads"
        print(f"fold {fold}: " + ", ".join(f"{len(records[b])} models at {b} bit" for b in sorted(records, reverse=True)),
              flush=True)
        A = records[32]
        for bits in (8, 4, 2, 1):
            if bits not in records:
                continue
            B = records[bits]
            designs = [(A, B, f"fold {fold}, {bits} bit")]
            if len(A) > 3:                                                   # the three models of Table 4
                designs.append((A[:3], B[:3], f"fold {fold}, {bits} bit, 3 seeds"))
            for a, b, label in designs:
                for measure in MEASURES:
                    rows += rows_for(a, b, fold, bits, measure, args.draws, label)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
