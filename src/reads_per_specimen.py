#!/usr/bin/env python3
"""
How many reads does a specimen-level call need?

From per-read evaluation records (src/evaluate_tree.py): for each number of
reads n, n reads of every test specimen are drawn at random without
replacement and the specimen is called by their majority vote. Reports the
fraction of specimens called correctly for every record and n.

    python src/reads_per_specimen.py results/eval_h64x32/b4_f*_s0.npz --out results/reads_per_specimen_h64x32.csv
"""

import argparse
import csv
import json

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--reads", type=int, nargs="+", default=[1, 3, 10, 30, 100, 300, 1000, 4000])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rows = []
    for path in args.files:
        data = np.load(path, allow_pickle=False)
        meta = json.loads(str(data["meta"]))
        truth, specimen, pred = data["truth"][:, 2].astype(np.int64), data["specimen"], data["hard"][:, 2].astype(np.int64)
        rng = np.random.default_rng(args.seed)
        order = np.lexsort((rng.random(len(specimen)), specimen))        # reads grouped by specimen, shuffled within
        ids, first, counts = np.unique(specimen[order], return_index=True, return_counts=True)
        classes = int(max(pred.max(), truth.max())) + 1
        for n in args.reads:
            right = 0
            for start, count in zip(first, counts):
                take = order[start:start + min(n, count)]
                right += np.bincount(pred[take], minlength=classes).argmax() == truth[take[0]]
            rows.append({"bits": meta["bits"], "fold": meta["fold"], "seed": meta["seed"], "reads": n,
                         "specimen_accuracy": right / len(ids)})
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(args.files)} records")


if __name__ == "__main__":
    main()
