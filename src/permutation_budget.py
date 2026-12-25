#!/usr/bin/env python3
"""
How many permutations the explanation of one tree needs.

For the reads that a reference attribution file explains (src/explain.py, 512 permutations), the Shapley values of the
same tree are estimated again with fewer permutations, twice and independently at each number, and compared

  with the reference        rank agreement of the first estimate with the stored 512-permutation attribution (the
                            quantity of the tables of cheaper attributions, src/cheap_explain.py, extended to 128 and to
                            a second 512-permutation estimate, which gives the noise of the reference itself)
  between the two estimates rank agreement of two independent estimates with the same number of permutations

each over the 5-mers present in the read, for the whole path (sum of the three levels), together with the share of the
ten highest-ranked 5-mers that the two explanations have in common. The permutations are drawn from generators that
neither the reference (permutation seed 0) nor each other share.

Two rows are written for each number of permutations: the 468 reads that src/cheap_explain.py and src/robustness.py use
(every fourth read of the reference file) and all reads of the file. The interval is a bootstrap over the species of
the reads (the reads of a species are not independent). --per_read stores the values of every read.

    python src/permutation_budget.py --checkpoint checkpoints/<name>.pt \
        --reference results/attribution_c96/<name>_p0.npz --label "96 kB tree" --out results/budget_c96/<name>.csv
"""

import argparse
import csv
import json
import os

import numpy as np
import torch

from analyse_attribution import spearman
from explain import PathScorer, load_tree, shapley_read
from tree import Dataset


def top10(values):
    return set(torch.argsort(values, descending=True)[:10].tolist())


def cluster_interval(values, clusters, draws, rng):
    """95% interval of the mean over reads when the species are drawn again."""
    valid = ~np.isnan(values)
    names, index = np.unique(clusters[valid], return_inverse=True)
    sums = np.bincount(index, weights=values[valid], minlength=len(names))
    counts = np.bincount(index, minlength=len(names)).astype(float)
    weights = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=draws).astype(float)
    means = (weights @ sums) / np.maximum(weights @ counts, 1e-12)
    return [float(v) for v in np.percentile(means, [2.5, 97.5])]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--reference", required=True, help="attribution file of the same tree (explain.py, 512 permutations)")
    parser.add_argument("--out", required=True, help="CSV, one row per number of permutations and set of reads")
    parser.add_argument("--per_read", default=None, help="CSV with the values of every read")
    parser.add_argument("--label", default="")
    parser.add_argument("--budgets", type=int, nargs="+", default=[2, 8, 32, 128, 512])
    parser.add_argument("--subset", type=int, default=468, help="size of the subset shared with cheap_explain.py")
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument("--encoded_dir", default="data/encoded")
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    args = parser.parse_args()

    device = torch.device("cuda")
    train_args = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["args"]
    data = Dataset(args.encoded_dir, args.genome_manifest, train_args["levels"], device)
    models, _ = load_tree(args.checkpoint, data, device)
    reference = np.load(args.reference)
    meta = json.loads(str(reference["meta"]))
    assert os.path.basename(meta["checkpoint"]) == os.path.basename(args.checkpoint), "the reference is of another tree"
    assert meta.get("target", "true") == "true" and meta.get("reference", "empty") == "empty", "the reference is not the paper's attribution"
    count = len(reference["read_index"])
    step = max(1, count // args.subset)
    in_subset = np.zeros(count, dtype=bool)
    in_subset[np.arange(0, count, step)[:args.subset]] = True          # the reads of cheap_explain.py and robustness.py

    first = torch.Generator(device=device).manual_seed(11)
    second = torch.Generator(device=device).manual_seed(12)
    names = ["with_reference", "top10_with_reference", "two_estimates", "top10_two_estimates"]
    values = {(n, name): np.full(count, np.nan) for n in args.budgets for name in names}
    kmers = np.full(count, np.nan)
    with torch.no_grad():
        for row in range(count):
            read = torch.tensor(int(reference["read_index"][row]), device=device)
            x = data.unpack(read.view(1))[0]
            present = torch.nonzero(x > 0).flatten()
            m = len(present)
            if m < 14:
                continue
            kmers[row] = m
            ref = torch.from_numpy(reference["phi"][row].sum(1)).to(device)[present]
            ref_np = ref.cpu().numpy().astype(np.float64)
            scorer = PathScorer(data, models, data.labels[read])
            for n in args.budgets:
                a = shapley_read(scorer, present, n, first)[0].sum(1)
                b = shapley_read(scorer, present, n, second)[0].sum(1)
                a_np, b_np = a.cpu().numpy().astype(np.float64), b.cpu().numpy().astype(np.float64)
                values[(n, "with_reference")][row] = spearman(a_np, ref_np)
                values[(n, "top10_with_reference")][row] = len(top10(ref) & top10(a)) / 10
                values[(n, "two_estimates")][row] = spearman(a_np, b_np)
                values[(n, "top10_two_estimates")][row] = len(top10(a) & top10(b)) / 10

    species = reference["labels"][:, -1]              # the true species: the reference explains the true class
    rng = np.random.default_rng(0)
    rows = []
    for reads_set, mask in (("subset", in_subset & ~np.isnan(kmers)), ("all", ~np.isnan(kmers))):
        for n in args.budgets:
            row = {"label": args.label, "checkpoint": args.checkpoint, "fold": train_args["fold"], "seed": train_args["seed"],
                   "reads_set": reads_set, "reads": int(mask.sum()), "species": int(len(np.unique(species[mask]))),
                   "permutations": n, "reference_permutations": meta["permutations"],
                   "evaluations": float(n * np.mean(kmers[mask]))}
            for name in ("with_reference", "two_estimates"):
                v = values[(n, name)][mask]
                low, high = cluster_interval(v, species[mask], args.draws, rng)
                row[f"agreement_{name}"] = float(np.nanmean(v))
                row[f"agreement_{name}_low"], row[f"agreement_{name}_high"] = low, high
                row[f"agreement_{name}_median"] = float(np.nanmedian(v))
                row[f"agreement_{name}_q05"] = float(np.nanpercentile(v, 5))
                row[f"top10_{name}"] = float(np.nanmean(values[(n, "top10_" + name)][mask]))
            rows.append(row)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    if args.per_read:
        with open(args.per_read, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["read_index", "species", "in_subset", "kmers"] + [f"{name}_{n}" for n in args.budgets for name in names])
            for row in range(count):
                if np.isnan(kmers[row]):
                    continue
                writer.writerow([int(reference["read_index"][row]), int(species[row]), int(in_subset[row]), int(kmers[row])]
                                + [f"{values[(n, name)][row]:.5f}" for n in args.budgets for name in names])
    for row in rows:
        print(f"{row['reads_set']:>6} {row['reads']:5d} reads  {row['permutations']:4d} permutations: with the reference "
              f"{row['agreement_with_reference']:.4f} ({row['agreement_with_reference_low']:.4f}, {row['agreement_with_reference_high']:.4f}), "
              f"two estimates {row['agreement_two_estimates']:.4f}")


if __name__ == "__main__":
    main()
