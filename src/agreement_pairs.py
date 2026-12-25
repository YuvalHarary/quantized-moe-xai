#!/usr/bin/env python3
"""
Agreement of explanations between networks, grouped by the precisions
compared, with an interval for the difference from the retraining baseline.

Input: attribution files of the same reads (src/explain.py with either target,
or src/real_explain.py). For every pair of networks, the agreement of a read
is the rank correlation of the two attributions over the 5-mers of the read.
Pairs are grouped by their two precisions and by whether they share a training
seed. The retraining baseline is the group "32 bit against 32 bit, different
seeds".

For every group the script gives the mean agreement and its difference from
the baseline, with a 95% interval from a bootstrap that draws the reads again
and, within each group, the pairs of networks again. The reads are the same in
every pair, so a draw of reads is applied to all pairs at once and the
difference is a paired one.

--same_call keeps, for each pair, only the reads on which the two files
explain the same class. For explanations of the predicted class
(src/explain.py --target predicted) these are the reads the two networks
classify alike; the table then also splits them into reads classified
correctly and wrongly.

    python src/agreement_pairs.py results/attribution_h64x32/b*_f0_s*_p0.npz --out results/agreement_pairs/f0.csv
"""

import argparse
import csv
import itertools
import json
import os

import numpy as np

from analyse_attribution import spearman


def load(path):
    saved = np.load(path, allow_pickle=False)
    meta = json.loads(str(saved["meta"]))
    return {"meta": meta, "phi": saved["phi"].sum(2), "labels": saved["labels"], "read_index": saved["read_index"],
            "true": saved["true_labels"] if "true_labels" in saved.files else saved["labels"]}


def interval(group, baseline, rng, draws):
    """Mean of `group` minus mean of `baseline` ([pairs, reads], nan where a read is not used), with a 95%
    interval over draws of the reads (shared) and of the pairs of each."""
    reads = group.shape[1]
    values = []
    for _ in range(draws):
        columns = rng.integers(reads, size=reads)
        a = group[rng.integers(len(group), size=len(group))][:, columns]
        b = baseline[rng.integers(len(baseline), size=len(baseline))][:, columns]
        values.append(np.nanmean(a) - np.nanmean(b))
    return float(np.nanmean(group) - np.nanmean(baseline)), float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="+")
    parser.add_argument("--same_call", action="store_true")
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    runs = [load(path) for path in args.files]
    runs = [r for r in runs if r["meta"]["perm_seed"] == 0]
    groups, subsets = {}, {}
    for a, b in itertools.combinations(runs, 2):
        ma, mb = a["meta"], b["meta"]
        if ma["fold"] != mb["fold"] or not np.array_equal(a["read_index"], b["read_index"]):
            continue
        if ma["bits"] < mb["bits"]:
            a, b, ma, mb = b, a, mb, ma
        rho = np.full(len(a["phi"]), np.nan)
        same = (a["labels"] == b["labels"]).all(1)
        for i in range(len(rho)):
            if args.same_call and not same[i]:
                continue
            present = (a["phi"][i] != 0) | (b["phi"][i] != 0)
            if present.sum() >= 12:
                rho[i] = spearman(a["phi"][i, present], b["phi"][i, present])
        key = (ma["bits"], mb["bits"], "same seed" if ma["seed"] == mb["seed"] else "different seeds")
        groups.setdefault(key, []).append(rho)
        correct = (a["labels"] == a["true"]).all(1)
        subsets.setdefault(key, []).append((same, correct))
    groups = {key: np.array(value) for key, value in groups.items()}
    baseline = groups.get((32, 32, "different seeds"))

    rng = np.random.default_rng(0)
    rows = []
    for key in sorted(groups, key=lambda k: (k[2], -k[0], -k[1])):
        g = groups[key]
        row = {"bits_a": key[0], "bits_b": key[1], "seeds": key[2], "pairs": len(g), "reads": g.shape[1],
               "reads_used_mean": float((~np.isnan(g)).sum(1).mean()), "agreement": float(np.nanmean(g)),
               "pair_min": float(np.nanmean(g, axis=1).min()), "pair_max": float(np.nanmean(g, axis=1).max())}
        if baseline is not None:
            row["difference_from_baseline"], row["ci_low"], row["ci_high"] = interval(g, baseline, rng, args.draws)
        if args.same_call:
            same = np.array([s for s, _ in subsets[key]])
            correct = np.array([c for _, c in subsets[key]])
            row["share_same_call"] = float(same.mean())
            row["agreement_same_call_correct"] = float(np.nanmean(np.where(same & correct, g, np.nan)))
            wrong = np.where(same & ~correct, g, np.nan)
            row["reads_same_call_wrong_mean"] = float((~np.isnan(wrong)).sum(1).mean())
            row["agreement_same_call_wrong"] = float(np.nanmean(wrong)) if (~np.isnan(wrong)).any() else ""
        rows.append(row)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print("  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))


if __name__ == "__main__":
    main()
