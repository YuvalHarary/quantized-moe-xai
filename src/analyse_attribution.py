#!/usr/bin/env python3
"""
Explanation quality from attribution files, one table per question.

Every input file holds the Shapley attributions of the same reads (same fold,
same read seed) for one network. The script writes, under --out_dir:

  faithfulness.csv   per network: how fast the output falls when the
                     highest-attributed 5-mers are removed, against random
                     removal, and the same for insertion
  agreement.csv      per pair of networks: how similar their attributions of
                     the same read are. Pairs at the same bit width with
                     different training seeds give the noise floor; pairs of
                     the same network with different permutation seeds give
                     the estimator's own noise; pairs at different bit widths
                     are the quantity of interest
  concentration.csv  per network: how many 5-mers carry half of a read's
                     attribution
  biology.csv        per network and level: correlation between the GC content
                     of each class's highest-attributed 5-mers and the GC
                     content of that class's genomes
  curves.csv, biology_points.csv   the points behind the two figures

All statistics are computed per read and then summarized over reads, so a
read is the unit of every confidence interval.
"""

import argparse
import csv
import itertools
import json
import os

import numpy as np

K = 5


def kmer_gc(index):
    """GC fraction of the 5-mer with this feature index (A, C, G, T = 0..3)."""
    digits = [(index >> (2 * i)) & 3 for i in range(K)]
    return sum(d in (1, 2) for d in digits) / K


KMER_GC = np.array([kmer_gc(i) for i in range(4 ** K)])


def rank(values):
    """Average ranks, ties shared."""
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values))
    ranks[order] = np.arange(len(values))
    # average the ranks of equal values
    sorted_values = values[order]
    start = 0
    for end in range(1, len(values) + 1):
        if end == len(values) or sorted_values[end] != sorted_values[start]:
            ranks[order[start:end]] = (start + end - 1) / 2
            start = end
    return ranks


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def summary(values):
    """Median, mean and a bootstrap 95% interval of the mean, over reads."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return {"n": 0, "median": "", "mean": "", "ci_low": "", "ci_high": ""}
    rng = np.random.default_rng(0)
    boots = rng.choice(values, size=(1000, len(values)), replace=True).mean(1)
    return {"n": len(values), "median": float(np.median(values)), "mean": float(values.mean()),
            "ci_low": float(np.percentile(boots, 2.5)), "ci_high": float(np.percentile(boots, 97.5))}


def load(path):
    data = np.load(path, allow_pickle=False)
    meta = json.loads(str(data["meta"]))
    return {"path": path, "meta": meta, "phi": data["phi"], "curves": data["curves"],
            "labels": data["labels"], "read_index": data["read_index"],
            "f_full": data["f_full"], "f_empty": data["f_empty"]}


def name_of(run):
    m = run["meta"]
    return f"b{m['bits']}_f{m['fold']}_s{m['seed']}_p{m['perm_seed']}"


def write(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def faithfulness(runs):
    rows = []
    for run in runs:
        curves = run["curves"].astype(np.float64)              # [reads, order, mode, points]
        for mode, mode_name in enumerate(("deletion", "insertion")):
            c = curves[:, :, mode, :]
            start, end = c[:, :, :1], c[:, :, -1:]
            span = np.where(np.abs(start - end) < 1e-9, np.nan, start - end)
            # Normalized so that every curve runs from 1 to 0 (deletion) or 0 to 1 (insertion).
            norm = (c - end) / span if mode == 0 else (c - start) / (-span)
            # Trapezoidal area over the fraction of 5-mers changed, [reads, order].
            area = (norm[:, :, 1:] + norm[:, :, :-1]).sum(2) / (2 * (c.shape[2] - 1))
            top, least, random = area[:, 0], area[:, 1], area[:, 2]
            # Deletion: smaller area under most-important-first is better.
            gain = random - top if mode == 0 else top - random
            rows.append({"run": name_of(run), "bits": run["meta"]["bits"], "seed": run["meta"]["seed"],
                         "mode": mode_name,
                         "area_most_important_first": float(np.nanmean(top)),
                         "area_least_important_first": float(np.nanmean(least)),
                         "area_random": float(np.nanmean(random)),
                         **{"gain_over_random_" + k: v for k, v in summary(gain).items()}})
    return rows


def curve_points(runs):
    """Median normalized deletion and insertion curves over the reads, one row per point. The median,
    because a read whose output barely differs from that of the empty read has a normalized curve of
    arbitrary size, and a few such reads would set a mean."""
    rows = []
    for run in runs:
        curves = run["curves"].astype(np.float64)
        points = curves.shape[3]
        for mode, mode_name in enumerate(("deletion", "insertion")):
            c = curves[:, :, mode, :]
            start, end = c[:, :, :1], c[:, :, -1:]
            span = np.where(np.abs(start - end) < 1e-9, np.nan, start - end)
            norm = (c - end) / span if mode == 0 else (c - start) / (-span)
            mean = np.nanmedian(norm, axis=0)                     # [order, points]
            for order, order_name in enumerate(("most important first", "least important first", "random")):
                for i in range(points):
                    rows.append({"run": name_of(run), "bits": run["meta"]["bits"], "seed": run["meta"]["seed"],
                                 "mode": mode_name, "order": order_name,
                                 "fraction_changed": i / (points - 1), "normalized_output": float(mean[order, i])})
    return rows


def agreement(runs, top_k):
    rows = []
    for a, b in itertools.combinations(runs, 2):
        if not np.array_equal(a["read_index"], b["read_index"]):
            continue
        ma, mb = a["meta"], b["meta"]
        if ma["bits"] == mb["bits"] and ma["seed"] == mb["seed"]:
            kind = "same network, different permutations"
        elif ma["bits"] == mb["bits"]:
            kind = "same bit width, different training seed"
        elif ma["seed"] == mb["seed"]:
            kind = "different bit width, same seed"
        else:
            kind = "different bit width, different seed"
        for level in list(range(a["phi"].shape[2])) + ["leaf"]:
            pa = a["phi"].sum(2) if level == "leaf" else a["phi"][:, :, level]
            pb = b["phi"].sum(2) if level == "leaf" else b["phi"][:, :, level]
            rho, overlap, sign = [], [], []
            for i in range(len(pa)):
                present = (a["phi"][i] != 0).any(1) | (b["phi"][i] != 0).any(1)
                if present.sum() < top_k + 2:
                    continue
                x, y = pa[i, present], pb[i, present]
                rho.append(spearman(x, y))
                top_a, top_b = set(np.argsort(-x)[:top_k]), set(np.argsort(-y)[:top_k])
                overlap.append(len(top_a & top_b) / top_k)
                sign.append(float((np.sign(x) == np.sign(y)).mean()))
            # The same comparison after averaging each class's reads: does the
            # class as a whole get the same explanation from both networks?
            depth = a["phi"].shape[2] - 1 if level == "leaf" else level
            class_rho = []
            for cls in np.unique(a["labels"][:, depth]):
                members = a["labels"][:, depth] == cls
                if members.sum() < 4:
                    continue
                x, y = pa[members].mean(0), pb[members].mean(0)
                used = (x != 0) | (y != 0)
                if used.sum() > top_k + 2:
                    class_rho.append(spearman(x[used], y[used]))
            rows.append({"run_a": name_of(a), "run_b": name_of(b), "kind": kind,
                         "bits_a": ma["bits"], "bits_b": mb["bits"],
                         "level": level if level == "leaf" else ma["levels"][level],
                         **{"spearman_" + k: v for k, v in summary(rho).items()},
                         f"top{top_k}_overlap_mean": float(np.mean(overlap)) if overlap else "",
                         "sign_agreement_mean": float(np.mean(sign)) if sign else "",
                         "class_level_spearman_mean": float(np.nanmean(class_rho)) if class_rho else "",
                         "classes_compared": len(class_rho)})
    return rows


def concentration(runs):
    rows = []
    for run in runs:
        leaf = np.abs(run["phi"].sum(2))
        half, share = [], []
        for values in leaf:
            values = np.sort(values[values > 0])[::-1]
            if len(values) == 0:
                continue
            cumulative = np.cumsum(values) / values.sum()
            half.append(int(np.searchsorted(cumulative, 0.5) + 1))
            share.append(half[-1] / len(values))
        rows.append({"run": name_of(run), "bits": run["meta"]["bits"], "seed": run["meta"]["seed"],
                     **{"kmers_for_half_" + k: v for k, v in summary(half).items()},
                     "fraction_of_read_for_half_mean": float(np.mean(share))})
    return rows


def biology(runs, genome_manifest, names, top_kmers):
    """GC content of each class's highest-attributed 5-mers against the GC
    content of its genomes, which no network was shown."""
    from tree import GENOME_TYPE
    with open(genome_manifest) as handle:
        genomes = list(csv.DictReader(handle))
    for g in genomes:
        g["gtype"] = GENOME_TYPE[g["moltype"]]
    rows, points = [], []
    for run in runs:
        levels = run["meta"]["levels"]
        for depth, level in enumerate(levels):
            class_gc = {}
            for g in genomes:
                class_gc.setdefault(g[level], []).append(float(g["gc"]))
            xs, ys, kept = [], [], []
            for cls, cls_name in enumerate(names[level]):
                rows_of = run["labels"][:, depth] == cls
                if rows_of.sum() == 0 or cls_name not in class_gc:
                    continue
                # Mean attribution of each 5-mer to this class's own gate at this level.
                mean_phi = run["phi"][rows_of, :, depth].mean(0)
                best = np.argsort(-mean_phi)[:top_kmers]
                xs.append(np.mean(class_gc[cls_name]))
                ys.append(KMER_GC[best].mean())
                kept.append(cls_name)
            if len(xs) >= 3:
                rows.append({"run": name_of(run), "bits": run["meta"]["bits"], "seed": run["meta"]["seed"],
                             "level": level, "classes": len(xs),
                             "pearson_gc": float(np.corrcoef(xs, ys)[0, 1]),
                             "spearman_gc": spearman(np.array(xs), np.array(ys))})
                for cls_name, x, y in zip(kept, xs, ys):
                    points.append({"run": name_of(run), "bits": run["meta"]["bits"], "seed": run["meta"]["seed"],
                                   "level": level, "class": cls_name, "genome_gc": x, "top_kmer_gc": y})
    return rows, points


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="+")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--checkpoint_for_names", default=None,
                        help="any checkpoint of the same tree; supplies the class names")
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--top_kmers", type=int, default=20)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    runs = sorted((load(path) for path in args.files),
                  key=lambda r: (-r["meta"]["bits"], r["meta"]["seed"], r["meta"]["perm_seed"]))

    write(os.path.join(args.out_dir, "faithfulness.csv"), faithfulness(runs))
    write(os.path.join(args.out_dir, "curves.csv"), curve_points(runs))
    write(os.path.join(args.out_dir, "agreement.csv"), agreement(runs, args.top_k))
    write(os.path.join(args.out_dir, "concentration.csv"), concentration(runs))
    if args.checkpoint_for_names:
        import torch
        names = torch.load(args.checkpoint_for_names, map_location="cpu", weights_only=False)["names"]
        summary_rows, point_rows = biology(runs, args.genome_manifest, names, args.top_kmers)
        write(os.path.join(args.out_dir, "biology.csv"), summary_rows)
        write(os.path.join(args.out_dir, "biology_points.csv"), point_rows)
    print(f"analysed {len(runs)} attribution files into {args.out_dir}")


if __name__ == "__main__":
    main()
