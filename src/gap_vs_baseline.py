#!/usr/bin/env python3
"""
Difference from the retraining baseline against the level of that baseline, for every tree, tree level and precision
whose explanations are stored.

A point is one (tree, fold, level or whole path, precision) for which the records under results/attribution*/ hold at
least two 32-bit models and at least one model of the lower precision, all explaining the same reads. For a point:

  baseline      mean agreement (Spearman rank correlation of the Shapley attributions of a read, averaged over the
                reads) of two separately trained 32-bit models
  difference    mean agreement of a b-bit model with a 32-bit model of another seed, minus the baseline
  interval      95% percentile bootstrap of src/agreement_models.py: species (runs for the sequenced reads) and,
                independently for each precision, the trained models are drawn again; same random-number sequence, so
                the whole-path and per-level rows of the main model equal results/agreement_models.csv and
                results/agreement_levels.csv
  half-width    half the length of that interval. The interval can lie inside the tolerance of +-0.02 only if the
                half-width is below 0.02 (column `resolves_tolerance`), so the half-width is the smallest difference
                the test could have resolved
  verdict       within: the interval lies inside +-0.02 (equivalent); outside: the interval lies wholly beyond one
                limit (a difference larger than the tolerance); undecided: the interval contains a limit
  t-interval    where both precisions have at least four models: difference +- t(n-1) * SE, with SE the jackknife
                standard error over the models (one seed left out of both precisions) combined with the bootstrap
                standard error over species, as in src/agreement_jackknife.py
  matched       where at least two b-bit models were explained: the baseline matched in precision,
                sqrt(A(32,32) * A(b,b)) (src/matched_baseline.py), the difference from it and its bootstrap interval
                (baseline recomputed in each draw)
  pair range    lowest and highest agreement over the model pairs, the only spread available where the bootstrap over
                models has a single b-bit model to draw

Per-level attribution is the attribution of the log-probability at that level alone (the third axis of the stored
array), as in the table of tree levels of the supplement. With the true label as target, the attribution at a level
depends only on the network of that level, so a level of a mixed tree is a point at the precision of that network: the
179 kB tree has a 32x32 root at 4 bits, 32x32 family networks at 2 bits and linear species networks at 4 bits; the
on-chip tree a 64x32 root at 2 bits, linear family networks at 4 bits and linear species networks at 2 bits. The root
of the on-chip tree and of its 32-bit counterpart are the root networks of the main model (first three seeds), and the
32-bit species networks of the two mixed trees are the same networks; the column `shares_networks_with` marks these
rows, which are not independent points.

Settings. `standard` is the setting of the paper's main comparison: test reads of the fold, attribution of the true
species from the empty read, 512 permutations. The other settings exist for the main model only: post-training
quantization (whole path and levels) and, for the whole path, attribution of the predicted species, sequenced reads,
a second starting input, and 128, 32 and 8 permutations. They are listed in the output and left out of the summary.

The summary printed at the end orders the points of each precision in the standard setting by their baseline, gives
the rank correlation between baseline and difference across the points, and counts the points above a baseline of
0.5 whose interval lies inside the tolerance. `--latex` prints the body of a table of the 4-bit and 2-bit points and
of the whole paths of the two mixed trees.

    python src/gap_vs_baseline.py --out results/gap_vs_baseline.csv --workers 16 --latex
"""

import argparse
import csv
import glob
import itertools
import os
import sys
from multiprocessing import Pool

import numpy as np

import agreement_models
from agreement_core import PairTables, Statistic, bootstrap
from agreement_models import pair_rho
from analyse_attribution import spearman

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
TOLERANCE = 0.02
T975 = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}   # t(0.975, df)
LEVELS = ("whole path", "genome type", "family", "species")          # index 0: sum of the three levels

# Trees in the standard setting. `levels`: network and precision at each level for the label of the lower-precision
# records (None: the precision of the label at every level). `shares`: levels whose networks belong to another tree.
TREES = [
    {"tree": "64x32 (main)", "dir": "attribution_h64x32", "folds": (0, 1), "arch": ("64x32",) * 3},
    {"tree": "128x64", "dir": "attribution_h128x64", "folds": (0,), "arch": ("128x64",) * 3},
    {"tree": "1024x128 (wide)", "dir": "attribution", "folds": (0,), "arch": ("1024x128",) * 3},
    {"tree": "179 kB mixed", "dir": "attribution_c192", "folds": (0,), "arch": ("32x32", "32x32", "linear"),
     "mixed": {4: (4, 2, 4)}, "shares": {3: "32-bit species networks of the on-chip tree"}},
    {"tree": "on-chip mixed", "dir": "attribution_c96", "folds": (0,), "arch": ("64x32", "linear", "linear"),
     "mixed": {2: (2, 4, 2)}, "shares": {1: "root of the 64x32 main model, first three seeds",
                                         3: "32-bit species networks of the 179 kB tree"}},
    {"tree": "64x32 (main), PTQ", "dir": "attribution_h64x32ptq", "folds": (0,), "arch": ("64x32",) * 3,
     "quantization": "PTQ", "setting": "post-training quantization",
     "shares": {0: "32-bit models of the 64x32 main model, first three seeds"}},
]

LATEX_TREE = {"64x32 (main)": r"$64\times32$ (main)", "128x64": r"$128\times64$", "1024x128 (wide)": r"$1024\times128$ (wide)",
              "179 kB mixed": r"179\,kB mixed", "on-chip mixed": "On-chip mixed"}
LATEX_NETWORK = {"64x32": r"$64\times32$", "32x32": r"$32\times32$", "linear": "linear"}

# Other settings of the main model, whole path only: (setting, folder, file suffix, folds, options).
SETTINGS = [
    ("predicted species, reads with the same call", "attribution_h64x32pred", "p0", (0,), {"same_call": True}),
    ("sequenced reads", "attribution_real", "p0", (0,), {}),
    ("second starting input", "attribution_h64x32_ref", "p0", (0, 1), {}),
    ("second starting input, 128 permutations", "attribution_h64x32_ref", "P128", (0, 1), {"any_perm_seed": True}),
    ("128 permutations", "attribution_h64x32_budget", "P128", (0, 1), {"any_perm_seed": True}),
    ("32 permutations", "attribution_h64x32_budget", "P32", (0, 1), {"any_perm_seed": True}),
    ("8 permutations", "attribution_h64x32_budget", "P8", (0, 1), {"any_perm_seed": True}),
]


class Tables(PairTables):
    """PairTables of src/agreement_core.py with the option of src/agreement_models.py to keep only the reads on which
    both models explain the same class."""

    def __init__(self, A, B, matched, same_call=False):
        self.matched = matched
        self.seeds_a = np.array([r["meta"]["seed"] for r in A])
        self.seeds_b = np.array([r["meta"]["seed"] for r in B])
        self.na, self.nb = len(A), len(B)
        self.cluster_ids, self.cluster_of = np.unique(A[0]["cluster"], return_inverse=True)
        self.nc = len(self.cluster_ids)
        self.rho_a = {(i, j): pair_rho(A[i], A[j], same_call) for i, j in itertools.combinations(range(self.na), 2)}
        self.rho_b = ({(i, j): pair_rho(B[i], B[j], same_call) for i, j in itertools.combinations(range(self.nb), 2)}
                      if matched else {})
        self.rho_x = {(i, j): pair_rho(A[i], B[j], same_call) for i in range(self.na) for j in range(self.nb)
                      if self.seeds_a[i] != self.seeds_b[j]}


def enumerate_points(results):
    """Every point whose records exist: a list of dicts with the files of the two precisions."""
    points = []

    def files(folder, bits, fold, suffix):
        return sorted(glob.glob(os.path.join(results, folder, f"b{bits}_f{fold}_s*_{suffix}.npz")))

    def labels(folder, fold, suffix):
        found = {int(os.path.basename(p).split("_")[0][1:]) for p in glob.glob(os.path.join(results, folder, f"b*_f{fold}_s*_{suffix}.npz"))}
        return sorted(found - {32}, reverse=True)

    for spec in TREES:
        for fold in spec["folds"]:
            a = files(spec["dir"], 32, fold, "p0")
            for label in labels(spec["dir"], fold, "p0"):
                b = files(spec["dir"], label, fold, "p0")
                if len(a) < 2 or not b:
                    continue
                per_level = spec.get("mixed", {}).get(label, (label,) * 3)
                for level in range(4):
                    if level == 0:
                        bits = str(label) if len(set(per_level)) == 1 else "/".join(str(x) for x in per_level)
                        network = spec["arch"][0] if len(set(spec["arch"])) == 1 else "/".join(spec["arch"])
                    else:
                        bits, network = str(per_level[level - 1]), spec["arch"][level - 1]
                    shares = spec.get("shares", {})
                    points.append({
                        "tree": spec["tree"], "setting": spec.get("setting", "standard"),
                        "quantization": spec.get("quantization", "QAT"), "fold": fold, "level": LEVELS[level],
                        "bits": bits, "network": network,
                        "shares_networks_with": shares.get(level, shares.get(0, "")) if level else shares.get(0, ""),
                        "files_a": a, "files_b": b, "level_index": None if level == 0 else level - 1,
                        "label_bits": label, "options": {}})
    for setting, folder, suffix, folds, options in SETTINGS:
        for fold in folds:
            a = files(folder, 32, fold, suffix)
            for label in labels(folder, fold, suffix):
                b = files(folder, label, fold, suffix)
                if len(a) < 2 or not b:
                    continue
                points.append({
                    "tree": "64x32 (main)", "setting": setting, "quantization": "QAT", "fold": fold,
                    "level": LEVELS[0], "bits": str(label), "network": "64x32", "shares_networks_with": "",
                    "files_a": a, "files_b": b, "level_index": None, "label_bits": label, "options": options})
    return points


def verdict(low, high):
    if -TOLERANCE < low and high < TOLERANCE:
        return "within"
    if high < -TOLERANCE or low > TOLERANCE:
        return "outside"
    return "undecided"


def compute(task):
    point, draws = task
    options = point["options"]
    agreement_models.LEVEL = point["level_index"]

    def load(files, bits):
        runs = [agreement_models.load(p) for p in files]
        runs = [r for r in runs if (options.get("any_perm_seed") or r["meta"]["perm_seed"] == 0) and r["meta"]["bits"] == bits]
        return sorted(runs, key=lambda r: r["meta"]["seed"])

    A, B = load(point["files_a"], 32), load(point["files_b"], point["label_bits"])
    assert all(np.array_equal(A[0]["read_index"], r["read_index"]) for r in A + B), "different reads"
    na, nb = len(A), len(B)
    has_matched = nb >= 2
    tables = Tables(A, B, matched=has_matched, same_call=options.get("same_call", False))
    sums = tables.sums()
    nc = tables.nc
    ones, all_a, all_b = np.ones(nc), np.arange(na), np.arange(nb)

    def pair_means(table):
        """Mean agreement of each pair of models over its valid reads."""
        return [float(np.nanmean(rho)) for rho in table.values()]

    stat = Statistic(tables, sums, matched=False)
    base_a, base_b, cross = stat.parts(ones, all_a, all_b)
    difference = cross - base_a
    boot = bootstrap(stat, nc, all_a, all_b, draws)
    low, high = (float(x) for x in np.percentile(boot["both"], [2.5, 97.5]))
    reads_valid = int(np.mean([np.sum(~np.isnan(r)) for r in tables.rho_x.values()]))
    base_pairs, cross_pairs = pair_means(tables.rho_a), pair_means(tables.rho_x)

    row = {k: point[k] for k in ("tree", "setting", "quantization", "fold", "level", "bits", "network")}
    row.update({
        "models_32": na, "models_b": nb, "clusters": nc, "reads": reads_valid,
        "baseline": base_a, "agreement_32_b": cross, "difference": difference,
        "low": low, "high": high, "half_width": (high - low) / 2, "resolves_tolerance": int((high - low) / 2 < TOLERANCE),
        "within_tolerance": int(-TOLERANCE < low and high < TOLERANCE), "verdict": verdict(low, high),
        "species_only_low": float(np.percentile(boot["clusters"], 2.5)), "species_only_high": float(np.percentile(boot["clusters"], 97.5)),
        "models_only_low": float(np.percentile(boot["models"], 2.5)), "models_only_high": float(np.percentile(boot["models"], 97.5)),
        "baseline_pairs": len(base_pairs), "baseline_pair_min": min(base_pairs), "baseline_pair_max": max(base_pairs),
        "cross_pairs": len(cross_pairs), "cross_pair_min": min(cross_pairs), "cross_pair_max": max(cross_pairs),
        "t_low": "", "t_high": "", "t_half_width": "", "t_within_tolerance": "",
        "agreement_b_b": "", "matched_baseline": "", "matched_difference": "", "matched_low": "", "matched_high": "",
        "matched_within_tolerance": "", "matched_t_low": "", "matched_t_high": "",
        "interval_note": "", "shares_networks_with": point["shares_networks_with"]})

    def student(statistic, theta, replicates):
        """t-interval of src/agreement_jackknife.py: jackknife over seeds, bootstrap over species."""
        seeds = sorted(set(tables.seeds_a) & set(tables.seeds_b))
        loo = []
        for s in seeds:
            keep_a = np.array([i for i in range(na) if tables.seeds_a[i] != s])
            keep_b = np.array([i for i in range(nb) if tables.seeds_b[i] != s])
            loo.append(statistic(ones, keep_a, keep_b)[0])
        loo = np.array(loo)
        n = len(loo)
        se_models = float(np.sqrt((n - 1) / n * np.sum((loo - loo.mean()) ** 2)))
        se = float(np.hypot(se_models, float(np.std(replicates["clusters"], ddof=1))))
        return theta - T975[n - 1] * se, theta + T975[n - 1] * se

    jackknife = na >= 4 and nb >= 4
    if jackknife:
        t_low, t_high = student(stat, difference, boot)
        row.update({"t_low": t_low, "t_high": t_high, "t_half_width": (t_high - t_low) / 2,
                    "t_within_tolerance": int(-TOLERANCE < t_low and t_high < TOLERANCE)})
    if has_matched:
        matched = Statistic(tables, sums, matched=True)
        m_difference, m_base = matched(ones, all_a, all_b)
        base_b = matched.parts(ones, all_a, all_b)[1]
        m_boot = bootstrap(matched, nc, all_a, all_b, draws)
        m_low, m_high = (float(x) for x in np.percentile(m_boot["both"], [2.5, 97.5]))
        row.update({"agreement_b_b": base_b, "matched_baseline": m_base, "matched_difference": m_difference,
                    "matched_low": m_low, "matched_high": m_high,
                    "matched_within_tolerance": int(-TOLERANCE < m_low and m_high < TOLERANCE)})
        if jackknife:
            row["matched_t_low"], row["matched_t_high"] = student(matched, m_difference, m_boot)
    notes = []
    if nb == 1:
        notes.append("one b-bit model: the interval counts the 32-bit models and the species only; see the pair range")
    elif min(na, nb) == 3:
        notes.append("three models of a precision: bootstrap over three models, no t-interval")
    if min(na, nb) >= 4 and na != nb:
        notes.append("t-interval over the seeds present at both precisions")
    row["interval_note"] = "; ".join(notes)
    return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}


def fmt(x):
    s = f"{abs(x):.3f}"
    return f"$-{s}$" if x < 0 else s


def rank_correlation(rows, shuffles=20000):
    """Spearman correlation of baseline and difference across points, and the share of random pairings of the two
    columns whose correlation is at least as far from zero (the points share models, so this share is a guide only)."""
    if len(rows) < 4:
        return float("nan"), float("nan")
    x, y = np.array([r["baseline"] for r in rows]), np.array([r["difference"] for r in rows])
    rho = spearman(x, y)
    rng = np.random.default_rng(0)
    null = np.array([spearman(x, rng.permutation(y)) for _ in range(shuffles)])
    return rho, float(np.mean(np.abs(null) >= abs(rho) - 1e-12))


def summary(rows, latex):
    standard = [r for r in rows if r["setting"] == "standard"]
    for bits in ("8", "4", "2", "1"):
        points = sorted((r for r in standard if r["bits"] == bits), key=lambda r: r["baseline"])
        print(f"\n== {bits}-bit points of the standard setting, by baseline ({len(points)} points)")
        for r in points:
            t = f" t ({r['t_low']:+.4f}, {r['t_high']:+.4f})" if r["t_low"] != "" else ""
            m = (f"  matched {r['matched_baseline']:.3f} {r['matched_difference']:+.3f} ({r['matched_low']:+.3f}, {r['matched_high']:+.3f})"
                 if r["matched_baseline"] != "" else "")
            print(f"  {r['baseline']:.3f}  {r['difference']:+.4f} ({r['low']:+.4f}, {r['high']:+.4f}) half-width {r['half_width']:.4f} "
                  f"{r['verdict']:9s}{t}{m}  | {r['tree']}, fold {r['fold']}, {r['level']}, {r['network']}, models {r['models_32']}/{r['models_b']}"
                  + (f" [shares: {r['shares_networks_with']}]" if r["shares_networks_with"] else ""))
        independent = [r for r in points if not (r["tree"] == "on-chip mixed" and r["level"] == "genome type")]
        subsets = {"all points": points,
                   "without the level that repeats main-model networks": independent,
                   "whole paths": [r for r in independent if r["level"] == LEVELS[0]],
                   "single levels": [r for r in independent if r["level"] != LEVELS[0]],
                   "fold 0": [r for r in independent if r["fold"] == 0],
                   "networks with hidden layers": [r for r in independent if r["network"] != "linear"]}
        for name, subset in subsets.items():
            rho, share = rank_correlation(subset)
            print(f"  rank correlation of baseline and difference, {name}: {rho:+.3f} (n = {len(subset)}, random pairings as extreme: {share:.3f})")
        within = [r for r in points if r["within_tolerance"]]
        print(f"  interval inside +-{TOLERANCE}: {len(within)} of {len(points)} points")
        for name, subset in (("any number of models", within),
                             ("at least three models of each precision", [r for r in within if min(r["models_32"], r["models_b"]) >= 3]),
                             ("seven models of each precision", [r for r in within if min(r["models_32"], r["models_b"]) >= 7]),
                             ("whole path", [r for r in within if r["level"] == LEVELS[0]])):
            if subset:
                top = max(subset, key=lambda r: r["baseline"])
                print(f"    highest baseline inside, {name}: {top['baseline']:.3f} ({top['tree']}, fold {top['fold']}, {top['level']}, "
                      f"models {top['models_32']}/{top['models_b']})")
        t_fail = [r for r in within if r["t_within_tolerance"] == 0]
        for r in t_fail:
            print(f"    bootstrap interval inside but t-interval not: {r['tree']}, fold {r['fold']}, {r['level']} ({r['t_low']:+.4f}, {r['t_high']:+.4f})")
        above = [r for r in points if r["baseline"] > 0.5]
        print(f"  points above a baseline of 0.5: {len(above)}; inside the tolerance: {sum(r['within_tolerance'] for r in above)}")
    mixed = [r for r in standard if "/" in r["bits"]]
    print("\n== whole paths of the mixed trees")
    for r in mixed:
        print(f"  {r['baseline']:.3f}  {r['difference']:+.3f} ({r['low']:+.3f}, {r['high']:+.3f}) {r['verdict']}  | {r['tree']}, {r['bits']} bit")
    if latex:
        print("\n% Tree & Level & Bits & Models & Baseline & Difference (95% interval) & Within +-0.02")
        table = sorted((r for r in standard if r["bits"] in ("4", "2") or "/" in r["bits"]), key=lambda r: r["baseline"])
        for r in table:
            tree = LATEX_TREE[r["tree"]]
            if len({q["fold"] for q in standard if q["tree"] == r["tree"]}) > 1:
                tree += f", fold {r['fold']}"
            level = r["level"].capitalize()
            if r["level"] != LEVELS[0] and "mixed" in r["tree"]:
                level += " (" + LATEX_NETWORK[r["network"]] + ")"
            answer = {"within": "yes", "outside": "no", "undecided": "no (undecided)"}[r["verdict"]]
            print(f"{tree} & {level} & {r['bits']} & {r['models_32']}/{r['models_b']} & {r['baseline']:.3f} & "
                  f"{fmt(r['difference'])} ({fmt(r['low'])}, {fmt(r['high'])}) & {answer} \\\\")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results", default=os.path.join(ROOT, "results"), help="folder that holds attribution*/")
    parser.add_argument("--out", default=os.path.join(ROOT, "results", "gap_vs_baseline.csv"))
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--latex", action="store_true", help="print the body of a table of the 4-bit and 2-bit points")
    parser.add_argument("--summary_only", action="store_true", help="read --out and print the summary")
    args = parser.parse_args()

    if args.summary_only:
        rows = list(csv.DictReader(open(args.out)))
        for r in rows:
            for k, v in r.items():
                if k in ("fold", "models_32", "models_b", "clusters", "reads", "within_tolerance", "resolves_tolerance",
                         "t_within_tolerance", "matched_within_tolerance", "baseline_pairs", "cross_pairs"):
                    r[k] = int(v) if v != "" else ""
                elif v != "" and k not in ("tree", "setting", "quantization", "level", "bits", "network", "verdict", "interval_note", "shares_networks_with"):
                    r[k] = float(v)
        summary(rows, args.latex)
        return

    points = enumerate_points(args.results)
    if not points:
        sys.exit(f"no attribution records under {args.results}")
    print(f"{len(points)} points", flush=True)
    with Pool(args.workers) as pool:
        rows = pool.map(compute, [(p, args.draws) for p in points], chunksize=1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary(rows, args.latex)


if __name__ == "__main__":
    main()
