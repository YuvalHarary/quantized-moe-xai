#!/usr/bin/env python3
"""
Thresholds fixed on the validation fold and applied to the test fold.

The forwarding rule of the edge node (forward the specimens with the smallest vote margin) and margin-adaptive
gating (keep a second branch where a gate margin is small) were evaluated with a threshold taken as a quantile of
the test margins. A deployed node cannot see the test margins. Here the quantile is taken from the per-read records of
the validation fold (src/evaluate_tree.py --split val) and the threshold is then applied to the test fold.

    python src/thresholds_on_validation.py --bits 4 --out results/thresholds_val.csv
"""

import argparse
import csv

import numpy as np

from analyse_eval import load, specimen_accuracy


def vote_margin(record):
    truth = record["truth"][:, 2].astype(np.int64)
    pred = record["hard"][:, 2].astype(np.int64)
    ids, inverse = np.unique(record["specimen"], return_inverse=True)
    votes = np.zeros((len(ids), int(max(pred.max(), truth.max())) + 1), dtype=np.int64)
    np.add.at(votes, (inverse, pred), 1)
    spec_truth = np.zeros(len(ids), dtype=np.int64)
    spec_truth[inverse] = truth
    ordered = np.sort(votes, axis=1)
    margin = (ordered[:, -1] - ordered[:, -2]) / votes.sum(1)
    return margin, votes.argmax(1) == spec_truth


def adaptive(record, threshold):
    truth = record["truth"][:, 2].astype(np.int64)
    m1, m2 = record["m1"].astype(np.float32), record["m2"].astype(np.float32)
    rows = np.arange(len(truth))
    w1 = (m1 < threshold).astype(np.int64)
    w2 = (m2[rows, w1] < threshold).astype(np.int64)
    pred = record["beam"][rows, w1, w2].astype(np.int64)
    return {"networks": float((3 + w1 + w2).mean()), "widened": float((w1.sum() + w2.sum()) / (2 * len(truth))),
            "read_accuracy": float((pred == truth).mean()),
            "specimen_accuracy": specimen_accuracy(pred, truth, record["specimen"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--bits", type=int, nargs="+", default=[32, 4, 1])
    parser.add_argument("--tag", default="h64x32")
    parser.add_argument("--forward", type=float, nargs="+", default=[0.02, 0.05])
    parser.add_argument("--widen", type=float, nargs="+", default=[0.07, 0.23])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rows = []
    for bits in args.bits:
        for fold in range(5):
            test = load(f"results/eval_{args.tag}/b{bits}_f{fold}_s0.npz")
            val = load(f"results/eval_{args.tag}_val/b{bits}_f{fold}_s0.npz")
            m_test, right_test = vote_margin(test)
            m_val, _ = vote_margin(val)
            for q in args.forward:
                for source, margins in (("validation", m_val), ("test", m_test)):
                    t = np.quantile(margins, q)
                    sent = m_test <= t if source == "validation" else m_test <= np.sort(m_test)[max(int(round(q * len(m_test))) - 1, 0)]
                    rows.append({"kind": "forwarding", "bits": bits, "fold": fold, "target": q, "threshold_from": source,
                                 "forwarded": float(sent.mean()), "accuracy_all": float(right_test.mean()),
                                 "accuracy_kept": float(right_test[~sent].mean()),
                                 "errors_forwarded": float((~right_test[sent]).sum() / max((~right_test).sum(), 1))})
            for q in args.widen:
                cand_val = np.concatenate([val["m1"].astype(np.float32), val["m2"][:, 0].astype(np.float32)])
                cand_test = np.concatenate([test["m1"].astype(np.float32), test["m2"][:, 0].astype(np.float32)])
                for source, cand in (("validation", cand_val), ("test", cand_test)):
                    # a quantile of the gate margins that is widened: q of the candidates
                    t = float(np.quantile(cand, q))
                    rows.append({"kind": "adaptive", "bits": bits, "fold": fold, "target": q, "threshold_from": source,
                                 "threshold": t, **adaptive(test, t)})
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    # summary over folds
    for kind in ("forwarding", "adaptive"):
        for bits in args.bits:
            for q in (args.forward if kind == "forwarding" else args.widen):
                for source in ("validation", "test"):
                    sel = [r for r in rows if r["kind"] == kind and r["bits"] == bits and r["target"] == q and r["threshold_from"] == source]
                    cols = ("forwarded", "accuracy_kept", "errors_forwarded") if kind == "forwarding" else ("widened", "networks", "read_accuracy", "specimen_accuracy")
                    stats = "  ".join(f"{c}={100 * np.mean([r[c] for r in sel]):.2f}±{100 * np.std([r[c] for r in sel], ddof=1):.2f}" if c != "networks"
                                      else f"{c}={np.mean([r[c] for r in sel]):.3f}" for c in cols)
                    print(f"{kind:10s} bits={bits:2d} q={q:.2f} from {source:10s} {stats}")


if __name__ == "__main__":
    main()
