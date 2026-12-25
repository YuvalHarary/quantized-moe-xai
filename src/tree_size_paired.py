#!/usr/bin/env python3
"""
Per-fold accuracy of the trees of every size and precision, and paired differences between trees on the same folds.

The comparisons of the paper (a 4-bit tree against a 1-bit tree of another size) were made between means over
different numbers of folds. Here every difference is taken fold by fold, on the folds that both trees were trained on.

    python src/tree_size_paired.py --out results/tree_size_paired.csv
"""

import argparse
import csv
import glob
import json
import os

import numpy as np

TAGS = {"32x32": "_h32x32", "64x32": "_h64x32", "128x64": "_h128x64", "256x64": "_h256x64", "512x128": "_h512x128",
        "1024x128": ""}


def load(model, bits, seed=0):
    out = {}
    for fold in range(5):
        path = f"results/runs/gtype-family-species_b{bits}_f{fold}_s{seed}{TAGS[model]}.json"
        if os.path.exists(path):
            with open(path) as handle:
                r = json.load(handle)
            out[fold] = (100 * r["per_specimen"]["hard_leaf"], 100 * r["per_read"]["hard_leaf"])
    return out


def paired(a, b, index):
    folds = sorted(set(a) & set(b))
    d = np.array([a[f][index] - b[f][index] for f in folds])
    sd = d.std(ddof=1) if len(d) > 1 else float("nan")
    return folds, d, sd


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rows = []
    for model in TAGS:
        for bits in (4, 1):
            data = load(model, bits)
            if not data:
                continue
            spec = np.array([v[0] for v in data.values()])
            read = np.array([v[1] for v in data.values()])
            rows.append({"kind": "tree", "model": model, "bits": bits, "folds": len(data),
                         "specimen_mean": spec.mean(), "specimen_sd": spec.std(ddof=1) if len(spec) > 1 else float("nan"),
                         "read_mean": read.mean(), "read_sd": read.std(ddof=1) if len(read) > 1 else float("nan")})
    comparisons = [("64x32", 4, "256x64", 1), ("64x32", 4, "128x64", 1), ("128x64", 4, "1024x128", 1),
                   ("1024x128", 4, "1024x128", 1), ("64x32", 4, "64x32", 32), ("128x64", 4, "128x64", 32)]
    for ma, ba, mb, bb in comparisons:
        a, b = load(ma, ba), load(mb, bb)
        for index, name in ((0, "specimen"), (1, "read")):
            folds, d, sd = paired(a, b, index)
            if not len(folds):
                continue
            rows.append({"kind": "paired", "model": f"{ma} {ba} bit minus {mb} {bb} bit", "bits": f"{name}", "folds": len(folds),
                         "specimen_mean": d.mean(), "specimen_sd": sd,
                         "read_mean": float("nan"), "read_sd": float("nan"),
                         "per_fold": " ".join(f"{x:+.2f}" for x in d), "positive_folds": int((d > 0).sum())})
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print("  ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))


if __name__ == "__main__":
    main()
