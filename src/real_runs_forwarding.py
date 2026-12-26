#!/usr/bin/env python3
"""
The forwarding rule of the edge node applied to the public sequencing runs.

The edge node forwards a specimen whose vote margin (the share of the reads for
the winning species minus the share for the runner-up) is at most a threshold,
the 5% quantile of the margins of the simulated validation specimens of the fold
(src/forwarding_curve.py). This script applies the threshold of fold 0 to the
vote margins of the public runs (src/recount_real_runs.py) for the 4-bit main
model and the on-chip tree, in the groups of src/real_reads_aligned.py, and
reports the runs forwarded, the runs retained and how many of each are correct.

It also averages the simulated per-read accuracy of the on-chip tree over the
species of the runs with detectable virus, as src/real_matched_simulated.py does
for the uniform trees.

    python src/real_runs_forwarding.py --out results/real_runs_forwarding.csv
"""

import argparse
import csv
import json

import numpy as np

TREES = {"main, 4 bit": ("gtype-family-species_b4_f0_s0_h64x32.pt", "main@4"),
         "on-chip": ("gtype-family-species_b2_f0_s0_c96.pt", "mixed96kB")}
GROUPS = ("at least 10% viral", "below 10% viral", "no detectable virus")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--aligned", default="results/real_reads_aligned_c96.json")
    parser.add_argument("--votes", default="results/real_reads_votes_c96.csv")
    parser.add_argument("--specimens", default="results/forwarding/specimens_all_reads.csv")
    parser.add_argument("--simulated", default="results/eval_c96/analysis_f0/disparity.csv")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--quantile", type=float, default=0.05)
    parser.add_argument("--out", default="results/real_runs_forwarding.csv")
    args = parser.parse_args()

    with open(args.aligned) as handle:
        aligned = json.load(handle)
    info = {r["run"]: r for r in aligned["runs"]}
    with open(args.votes, newline="") as handle:
        votes = list(csv.DictReader(handle))
    with open(args.specimens, newline="") as handle:
        specimens = list(csv.DictReader(handle))

    rows = []
    for name, (checkpoint, model) in TREES.items():
        margins = [float(r["margin"]) for r in specimens
                   if r["model"] == model and int(r["fold"]) == args.fold and r["split"] == "val"]
        threshold = float(np.quantile(margins, args.quantile))
        print(f"{name}: threshold {threshold:.4f} ({100 * args.quantile:g}% quantile of {len(margins)} validation margins, fold {args.fold})")
        for group in GROUPS:
            runs = [r for r in votes if r["checkpoint"] == checkpoint and info[r["run"]]["alignment_80_80_group"] == group]
            margin = np.array([float(r["voted_share"]) - float(r["second_share"]) for r in runs])
            right = np.array([int(r["identified"]) for r in runs], dtype=bool)
            sent = margin <= threshold
            print(f"  {group:<20} {len(runs):2d} runs, {right.sum():2d} correct; forwarded {sent.sum():2d}, "
                  f"{(sent & ~right).sum():2d} of the {(~right).sum():2d} misidentified among them; "
                  f"retained {(~sent).sum():2d}, {(right & ~sent).sum():2d} correct")
            for r, m, s in zip(runs, margin, sent):
                rows.append({"tree": name, "run": r["run"], "library": info[r["run"]]["library"], "group": group,
                             "viral_share": round(info[r["run"]]["alignment_80_80_share"], 4),
                             "species": r["species"], "voted_species": r["voted_species"], "identified": r["identified"],
                             "vote_margin": round(float(m), 4), "threshold": round(threshold, 4), "forwarded": int(s)})

    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", args.out)

    simulated = {}
    with open(args.simulated, newline="") as handle:
        for row in csv.DictReader(handle):
            if int(row["bits"]) == 2 and int(row["seed"]) == 0:
                simulated[row["species"]] = float(row["read_accuracy"])
    detectable = [r for r in aligned["runs"] if r["alignment_80_80_group"] != GROUPS[2]]
    tree = next(t for t in aligned["summary"]["alignment_80_80"]["trees"] if t["checkpoint"].endswith(TREES["on-chip"][0]))
    print(f"on-chip tree, reads correct on the species of the {len(detectable)} runs with detectable virus: "
          f"simulated {100 * np.mean([simulated[r['species']] for r in detectable]):.1f}%, "
          f"sequenced {100 * tree['viral_species_accuracy']:.1f}%")


if __name__ == "__main__":
    main()
