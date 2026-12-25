#!/usr/bin/env python3
"""
Interval for the difference between the agreement of two precisions and the retraining baseline that counts the
models as well as the reads.

src/agreement_pairs.py draws the reads again and, within each pair type, the pairs of networks. The pairs share
models (the baseline pairs of three 32-bit models are three pairs), and the reads of a species or of a run are not
independent. Here the agreement of every pair of models is computed for every read, and the interval comes from a
bootstrap whose units are

  clusters   the species of the test reads (or the runs of the sequenced reads), models fixed
  models     the trained models of both precisions (pairs built from the drawn models, a model never paired with
             itself or with the model of the other precision that has the same seed), reads fixed
  both       the two together.

The difference is that of the mean agreement of a pair (model a of the first precision, model b of the second, seeds
different) from the mean agreement of two models of the first precision with different seeds.

    python src/agreement_models.py results/attribution_h64x32/b{32,4}_f0_s*_p0.npz --arm_a 32 --arm_b 4 --out out.csv
"""

import argparse
import csv
import itertools
import json
import os

import numpy as np

from analyse_attribution import spearman


LEVEL = None          # None: the whole path (sum of the three nodes); 0, 1, 2: one level of the tree


def load(path):
    saved = np.load(path, allow_pickle=False)
    meta = json.loads(str(saved["meta"]))
    cluster = saved["run"] if "run" in saved.files else saved["labels"][:, 2]
    return {"meta": meta, "phi": saved["phi"].sum(2) if LEVEL is None else saved["phi"][:, :, LEVEL], "read_index": saved["read_index"], "cluster": cluster,
            "labels": saved["labels"]}


def pair_rho(a, b, same_call=False):
    present = (a["phi"] != 0) | (b["phi"] != 0)
    same = (a["labels"] == b["labels"]).all(1)
    rho = np.full(len(a["phi"]), np.nan)
    for i in range(len(rho)):
        if present[i].sum() >= 12 and (same[i] or not same_call):
            rho[i] = spearman(a["phi"][i, present[i]], b["phi"][i, present[i]])
    return rho


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="+")
    parser.add_argument("--arm_a", type=int, default=32)
    parser.add_argument("--arm_b", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", help="use only these seeds")
    parser.add_argument("--any_perm_seed", action="store_true",
                        help="use records of every permutation seed (default: seed 0 only, which leaves out the second estimates p1); "
                             "for explanations at a small number of permutations, where every model has its own seed")
    parser.add_argument("--same_call", action="store_true",
                        help="only the reads on which the two files explain the same class (explanations of the predicted class)")
    parser.add_argument("--level", type=int, choices=[0, 1, 2], help="attribution of one level of the tree instead of the whole path")
    parser.add_argument("--subsets", type=int, default=0,
                        help="also report this many random draws of three models of each precision (difference and interval)")
    parser.add_argument("--matched", action="store_true",
                        help="baseline matched to the precision: the geometric mean of the agreements of two models of the first and of two "
                             "models of the second precision, instead of the agreement of two models of the first precision")
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument("--label", default="")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    global LEVEL
    LEVEL = args.level
    runs = [load(p) for p in args.files]
    runs = [r for r in runs if (args.any_perm_seed or r["meta"]["perm_seed"] == 0) and (args.seeds is None or r["meta"]["seed"] in args.seeds)]
    A = sorted((r for r in runs if r["meta"]["bits"] == args.arm_a), key=lambda r: r["meta"]["seed"])
    B = sorted((r for r in runs if r["meta"]["bits"] == args.arm_b), key=lambda r: r["meta"]["seed"])
    seeds_a = np.array([r["meta"]["seed"] for r in A])
    seeds_b = np.array([r["meta"]["seed"] for r in B])
    assert all(np.array_equal(A[0]["read_index"], r["read_index"]) for r in A + B), "different reads"
    clusters, cluster_of = np.unique(A[0]["cluster"], return_inverse=True)
    nc, na, nb = len(clusters), len(A), len(B)

    def sums(rho):
        valid = ~np.isnan(rho)
        s = np.bincount(cluster_of[valid], weights=rho[valid], minlength=nc)
        c = np.bincount(cluster_of[valid], minlength=nc).astype(float)
        return s, c

    SA, CA = np.zeros((na, na, nc)), np.zeros((na, na, nc))
    SX, CX = np.zeros((na, nb, nc)), np.zeros((na, nb, nc))
    for i, j in itertools.combinations(range(na), 2):
        s, c = sums(pair_rho(A[i], A[j], args.same_call))
        SA[i, j] = SA[j, i] = s
        CA[i, j] = CA[j, i] = c
    SB, CB = np.zeros((nb, nb, nc)), np.zeros((nb, nb, nc))
    if args.matched:
        for i, j in itertools.combinations(range(nb), 2):
            s, c = sums(pair_rho(B[i], B[j], args.same_call))
            SB[i, j] = SB[j, i] = s
            CB[i, j] = CB[j, i] = c
    for i in range(na):
        for j in range(nb):
            if seeds_a[i] != seeds_b[j]:
                SX[i, j], CX[i, j] = sums(pair_rho(A[i], B[j], args.same_call))

    def statistic(w, ia, ib):
        """Cross-pair mean minus baseline mean for cluster weights w and drawn models ia, ib."""
        pa = (SA @ w) / np.maximum(CA @ w, 1e-12)
        px = (SX @ w) / np.maximum(CX @ w, 1e-12)
        valid_a = (ia[:, None] != ia[None, :]) & (CA[np.ix_(ia, ia)].sum(2) > 0)
        base = pa[np.ix_(ia, ia)][valid_a].mean()
        if args.matched:
            pb = (SB @ w) / np.maximum(CB @ w, 1e-12)
            valid_b = (ib[:, None] != ib[None, :]) & (CB[np.ix_(ib, ib)].sum(2) > 0)
            base = float(np.sqrt(base * pb[np.ix_(ib, ib)][valid_b].mean()))
        valid_x = (seeds_a[ia][:, None] != seeds_b[ib][None, :]) & (CX[np.ix_(ia, ib)].sum(2) > 0)
        return px[np.ix_(ia, ib)][valid_x].mean() - base, base

    ones, ia0, ib0 = np.ones(nc), np.arange(na), np.arange(nb)
    point, base = statistic(ones, ia0, ib0)
    rng = np.random.default_rng(0)
    draws = {"clusters": [], "models": [], "both": []}
    for _ in range(args.draws):
        w = np.bincount(rng.integers(nc, size=nc), minlength=nc).astype(float)
        ia, ib = rng.integers(na, size=na), rng.integers(nb, size=nb)
        if len(set(ia)) > 1 and (not args.matched or len(set(ib)) > 1):
            draws["models"].append(statistic(ones, ia, ib)[0])
            draws["both"].append(statistic(w, ia, ib)[0])
        draws["clusters"].append(statistic(w, ia0, ib0)[0])
    if args.subsets:
        sub = []
        for _ in range(args.subsets):
            ia = np.sort(rng.choice(na, size=3, replace=False))
            ib = np.sort(rng.choice(nb, size=3, replace=False))
            wd = []
            while len(wd) < 300:
                ja, jb = ia[rng.integers(3, size=3)], ib[rng.integers(3, size=3)]
                if len(set(ja)) > 1:                       # a draw of one model repeated has no pair of distinct models
                    wd.append(statistic(np.bincount(rng.integers(nc, size=nc), minlength=nc).astype(float), ja, jb)[0])
            sub.append((statistic(ones, ia, ib)[0], *np.percentile(wd, [2.5, 97.5])))
        sub = np.array(sub)
        print(f"{args.label}: {args.subsets} draws of three models per precision: difference {sub[:,0].min():+.4f} to {sub[:,0].max():+.4f} "
              f"(5% to 95%: {np.percentile(sub[:,0], 5):+.4f} to {np.percentile(sub[:,0], 95):+.4f}); "
              f"share with interval within +-0.02: {np.mean((sub[:,1] > -0.02) & (sub[:,2] < 0.02)):.2f}; within +-0.01: {np.mean((sub[:,1] > -0.01) & (sub[:,2] < 0.01)):.2f}")
    row = {"label": args.label, "arm_a": args.arm_a, "arm_b": args.arm_b, "models_a": na, "models_b": nb,
           "clusters": nc, "baseline": base, "difference": point}
    for key, values in draws.items():
        low, high = np.percentile(values, [2.5, 97.5])
        row[f"{key}_low"], row[f"{key}_high"] = float(low), float(high)
    exists = os.path.exists(args.out)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)
    print("  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))


if __name__ == "__main__":
    main()
