#!/usr/bin/env python3
"""
Agreement of two trees as confidence, against abstention on one tree's margin.

A second core can run a second tree on the same read; a read is answered when
the two agree and flagged when they do not. The same fraction of reads can be
answered by one tree alone, keeping the reads on which it is most confident.
For pairs of per-read evaluation records (src/evaluate_tree.py) of the same
fold this reports

  * the fraction of reads on which the two trees agree (the coverage), the
    accuracy on those reads, and the share of the first tree's errors that
    falls on the reads where they disagree;
  * the accuracy of the first tree alone on its most confident reads at the
    same coverage, for each confidence score: the smallest gate margin, the
    probability of the path, and the margin of soft gating;
  * the same per specimen: a specimen's call is the majority of its answered
    reads.

    python src/two_models.py --pairs results/eval/b4_f0_s0.npz:results/eval/b32_f0_s0.npz --out results/two_models.csv
"""

import argparse
import csv
import json

import numpy as np


def load(path):
    data = np.load(path, allow_pickle=False)
    return {key: data[key] for key in data.files if key not in ("meta", "names")} | {"meta": json.loads(str(data["meta"]))}


def specimen_accuracy(pred, truth, specimen, answered):
    """Majority vote of the answered reads; a specimen with no answered read counts as wrong."""
    ids, inverse = np.unique(specimen, return_inverse=True)
    classes = int(max(pred.max(), truth.max())) + 1
    votes = np.zeros((len(ids), classes), dtype=np.int32)
    np.add.at(votes, (inverse[answered], pred[answered]), 1)
    spec_truth = np.zeros(len(ids), dtype=np.int64)
    spec_truth[inverse] = truth
    return float(((votes.argmax(1) == spec_truth) & (votes.sum(1) > 0)).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pairs", nargs="+", required=True, help="first.npz:second.npz, records of the same fold")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    rows = []
    for pair in args.pairs:
        first_path, second_path = pair.split(":")
        a, b = load(first_path), load(second_path)
        assert a["meta"]["fold"] == b["meta"]["fold"] and np.array_equal(a["truth"], b["truth"]), "records of different reads"
        truth = a["truth"][:, 2].astype(np.int64)
        specimen = a["specimen"]
        pred_a, pred_b = a["hard"][:, 2].astype(np.int64), b["hard"][:, 2].astype(np.int64)
        right_a, right_b = pred_a == truth, pred_b == truth
        agree = pred_a == pred_b
        coverage = float(agree.mean())
        k = int(agree.sum())
        everything = np.ones(len(truth), dtype=bool)
        row = {
            "first": f"b{a['meta']['bits']}_s{a['meta']['seed']}", "second": f"b{b['meta']['bits']}_s{b['meta']['seed']}",
            "fold": a["meta"]["fold"], "reads": len(truth),
            "accuracy_first": float(right_a.mean()), "accuracy_second": float(right_b.mean()),
            "specimen_accuracy_first": specimen_accuracy(pred_a, truth, specimen, everything),
            "coverage_agree": coverage, "accuracy_when_agree": float(right_a[agree].mean()),
            "errors_of_first_in_disagreement": float((~right_a & ~agree).sum() / max((~right_a).sum(), 1)),
            "specimen_accuracy_agree": specimen_accuracy(pred_a, truth, specimen, agree),
        }
        scores = {"gate_margin": a["gate_margin"].astype(np.float32).min(1),
                  "path_probability": a["gate_prob"].astype(np.float32).prod(1),
                  "soft_margin": a["soft_margin"].astype(np.float32)}
        for name, score in scores.items():
            answered = np.zeros(len(truth), dtype=bool)
            answered[np.argsort(-score, kind="stable")[:k]] = True
            used_pred = pred_a if name != "soft_margin" else a["soft"].astype(np.int64)
            row[f"accuracy_{name}_same_coverage"] = float((used_pred[answered] == truth[answered]).mean())
            row[f"errors_flagged_by_{name}"] = float(((used_pred != truth) & ~answered).sum() / max((used_pred != truth).sum(), 1))
            row[f"specimen_accuracy_{name}"] = specimen_accuracy(used_pred, truth, specimen, answered)
        rows.append(row)
        print(json.dumps({key: (round(value, 4) if isinstance(value, float) else value) for key, value in row.items()}))

    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
