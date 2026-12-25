#!/usr/bin/env python3
"""
Triage of specimens at an edge node: which can it settle, which should it pass on?

An edge node that classifies the reads of a specimen can report its call, or
pass the specimen on to a server that holds a full index of reference genomes.
The natural confidence of a call is the vote itself: the share of the
specimen's reads given to the winning species, minus the share of the
runner-up. From per-read evaluation records (src/evaluate_tree.py) this
reports, for every record and for a range of shares of specimens passed on
(the least confident first): the accuracy of the calls the node keeps, and the
share of all wrong calls that were passed on.

    python src/specimen_triage.py results/eval_h64x32/b4_f*_s0.npz --out results/triage_h64x32.csv
"""

import argparse
import csv
import json

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="+")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rows = []
    for path in args.files:
        data = np.load(path, allow_pickle=False)
        meta = json.loads(str(data["meta"]))
        truth, specimen, pred = data["truth"][:, 2].astype(np.int64), data["specimen"], data["hard"][:, 2].astype(np.int64)
        ids, inverse = np.unique(specimen, return_inverse=True)
        votes = np.zeros((len(ids), int(max(pred.max(), truth.max())) + 1), dtype=np.int64)
        np.add.at(votes, (inverse, pred), 1)
        spec_truth = np.zeros(len(ids), dtype=np.int64)
        spec_truth[inverse] = truth
        call = votes.argmax(1)
        ordered = np.sort(votes, axis=1)
        margin = (ordered[:, -1] - ordered[:, -2]) / votes.sum(1)
        right = call == spec_truth
        order = np.argsort(margin, kind="stable")                    # least confident first
        for passed_on in (0.0, 0.01, 0.02, 0.05, 0.1, 0.2):
            k = int(round(passed_on * len(ids)))
            kept, sent = order[k:], order[:k]
            rows.append({"bits": meta["bits"], "fold": meta["fold"], "seed": meta["seed"], "specimens": len(ids),
                         "passed_on": passed_on, "accuracy_all": float(right.mean()),
                         "accuracy_kept": float(right[kept].mean()),
                         "wrong_calls_passed_on": float((~right[sent]).sum() / max((~right).sum(), 1)),
                         "wrong_calls_kept": int((~right[kept]).sum()),
                         "median_margin": float(np.median(margin))})
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(args.files)} records, {len(rows)} rows")


if __name__ == "__main__":
    main()
