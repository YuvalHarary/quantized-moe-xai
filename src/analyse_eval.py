#!/usr/bin/env python3
"""
Tables from the per-read evaluation records (results/eval/*.npz).

  gating.csv         accuracy per read and per specimen under hard, soft and
                     beam gating, with the classifiers evaluated per read
  adaptive.csv       margin-adaptive gating: a gate keeps two branches only
                     when its margin is below a threshold; accuracy against
                     the mean number of classifiers evaluated, over thresholds
  risk_coverage.csv  abstention: reads are answered in order of decreasing
                     confidence; accuracy on the answered fraction
  disparity.csv      per class: accuracy of each network, so that the loss
                     from lower precision can be seen class by class
  disparity_summary.csv  per network: how evenly its accuracy loss against
                     the 32-bit network of the same fold and seed is spread
  ties.csv           fraction of reads whose gate has two equal best scores

A specimen's prediction is the most frequent prediction of its reads.
"""

import argparse
import csv
import json
import os

import numpy as np


def load(path):
    data = np.load(path, allow_pickle=False)
    record = {key: data[key] for key in data.files if key not in ("meta", "names")}
    record["meta"] = json.loads(str(data["meta"]))
    record["names"] = json.loads(str(data["names"]))
    return record


def tag(meta):
    return f"b{meta['bits']}_f{meta['fold']}_s{meta['seed']}"


def specimen_accuracy(pred, truth, specimen):
    """Majority vote per specimen."""
    ids, inverse = np.unique(specimen, return_inverse=True)
    classes = int(max(pred.max(), truth.max())) + 1
    votes = np.zeros((len(ids), classes), dtype=np.int32)
    np.add.at(votes, (inverse, pred.astype(np.int64)), 1)
    spec_truth = np.zeros(len(ids), dtype=np.int64)
    spec_truth[inverse] = truth
    return float((votes.argmax(1) == spec_truth).mean())


def write(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def gini(values):
    """Inequality of non-negative values: 0 when equal, towards 1 when one
    class carries everything."""
    values = np.sort(np.clip(np.asarray(values, dtype=float), 0, None))
    if values.sum() == 0:
        return 0.0
    n = len(values)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(values) / (n * values.sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="+")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.genome_manifest) as handle:
        genomes = list(csv.DictReader(handle))
    isolates = {}
    for g in genomes:
        isolates[g["species"]] = isolates.get(g["species"], 0) + 1

    gating, adaptive, risk, disparity, ties = [], [], [], [], []
    per_class = {}      # run tag -> accuracy per species
    for path in args.files:
        r = load(path)
        meta = r["meta"]
        name = tag(meta)
        truth = r["truth"][:, 2].astype(np.int64)
        specimen = r["specimen"]
        total = meta["classifiers"]

        # ---- gating regimes ----
        regimes = [("hard", r["hard"][:, 2], 3), ("beam (2,1)", r["beam"][:, 1, 0], 4),
                   ("beam (1,2)", r["beam"][:, 0, 1], 4), ("top-2", r["beam"][:, 1, 1], 5),
                   ("soft", r["soft"], total)]
        for regime, pred, cost in regimes:
            pred = pred.astype(np.int64)
            gating.append({"run": name, "bits": meta["bits"], "fold": meta["fold"], "seed": meta["seed"],
                           "regime": regime, "classifiers_per_read": cost,
                           "read_accuracy": float((pred == truth).mean()),
                           "specimen_accuracy": specimen_accuracy(pred, truth, specimen)})

        # ---- margin-adaptive gating ----
        m1, m2 = r["m1"].astype(np.float32), r["m2"].astype(np.float32)
        candidates = np.concatenate([m1, m2[:, 0]])
        thresholds = [0.0] + [float(np.quantile(candidates, q)) for q in
                              (0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75)] + [float("inf")]
        rows_index = np.arange(len(truth))
        for threshold in thresholds:
            w1 = (m1 < threshold).astype(np.int64)                       # 0 -> width 1, 1 -> width 2
            w2 = (m2[rows_index, w1] < threshold).astype(np.int64)
            pred = r["beam"][rows_index, w1, w2].astype(np.int64)
            adaptive.append({"run": name, "bits": meta["bits"], "fold": meta["fold"], "seed": meta["seed"],
                             "threshold": threshold, "classifiers_per_read": float((3 + w1 + w2).mean()),
                             "gate1_widened": float(w1.mean()), "gate2_widened": float(w2.mean()),
                             "read_accuracy": float((pred == truth).mean()),
                             "specimen_accuracy": specimen_accuracy(pred, truth, specimen)})

        # ---- risk against coverage ----
        correct = (r["hard"][:, 2].astype(np.int64) == truth)
        scores = {"smallest gate margin": r["gate_margin"].astype(np.float32).min(1),
                  "soft margin": r["soft_margin"].astype(np.float32),
                  "path probability": r["gate_prob"].astype(np.float32).prod(1)}
        for score_name, score in scores.items():
            used = correct if score_name != "soft margin" else (r["soft"].astype(np.int64) == truth)
            order = np.argsort(-score, kind="stable")
            cumulative = np.cumsum(used[order]) / np.arange(1, len(order) + 1)
            aurc = float(1 - cumulative.mean())                      # area under risk-coverage
            for coverage in [round(0.5 + 0.01 * i, 2) for i in range(51)]:
                k = max(1, int(round(coverage * len(order))))
                risk.append({"run": name, "bits": meta["bits"], "fold": meta["fold"], "seed": meta["seed"],
                             "confidence": score_name, "coverage": coverage,
                             "accuracy_on_answered": float(cumulative[k - 1]), "aurc": aurc})

        # ---- per class ----
        species_names = r["names"]["species"]
        family_of = {}
        hits = np.bincount(truth, weights=correct, minlength=len(species_names))
        counts = np.bincount(truth, minlength=len(species_names))
        fam_truth = r["truth"][:, 1].astype(np.int64)
        for cls in range(len(species_names)):
            if counts[cls]:
                family_of[cls] = int(fam_truth[truth == cls][0])
        acc = np.where(counts > 0, hits / np.maximum(counts, 1), np.nan)
        per_class[name] = acc
        for cls, cls_name in enumerate(species_names):
            if counts[cls]:
                disparity.append({"run": name, "bits": meta["bits"], "fold": meta["fold"], "seed": meta["seed"],
                                  "species": cls_name, "family": r["names"]["family"][family_of[cls]],
                                  "isolates": isolates.get(cls_name, ""), "test_reads": int(counts[cls]),
                                  "read_accuracy": float(acc[cls])})

        ties.append({"run": name, "bits": meta["bits"], "fold": meta["fold"], "seed": meta["seed"],
                     **{f"tied_{level}": float((r["tied"][:, d] if "tied" in r else r["gate_margin"][:, d] == 0).mean())
                        for d, level in enumerate(meta["levels"])},
                     "reads_with_a_tied_gate": float((r["tied"] if "tied" in r else r["gate_margin"] == 0).any(axis=1).mean())})

    # ---- how evenly is the loss against 32 bit spread over classes? ----
    summary = []
    for path in args.files:
        meta = load_meta(path)
        name = tag(meta)
        reference = f"b32_f{meta['fold']}_s{meta['seed']}"
        if meta["bits"] == 32 or reference not in per_class:
            continue
        loss = per_class[reference] - per_class[name]
        loss = loss[~np.isnan(loss)]
        ordered = np.sort(np.clip(loss, 0, None))[::-1]
        share = np.cumsum(ordered) / max(ordered.sum(), 1e-12)
        summary.append({"run": name, "bits": meta["bits"], "fold": meta["fold"], "seed": meta["seed"],
                        "classes": len(loss), "mean_loss": float(loss.mean()), "median_loss": float(np.median(loss)),
                        "largest_loss": float(loss.max()), "classes_that_gain": int((loss < 0).sum()),
                        "gini_of_loss": gini(loss),
                        "classes_carrying_half_the_loss": int(np.searchsorted(share, 0.5) + 1)})

    for file_name, rows in (("gating.csv", gating), ("adaptive.csv", adaptive), ("risk_coverage.csv", risk),
                            ("disparity.csv", disparity), ("disparity_summary.csv", summary), ("ties.csv", ties)):
        write(os.path.join(args.out_dir, file_name), rows)
    print(f"analysed {len(args.files)} evaluation records into {args.out_dir}")


def load_meta(path):
    return json.loads(str(np.load(path, allow_pickle=False)["meta"]))


if __name__ == "__main__":
    main()
