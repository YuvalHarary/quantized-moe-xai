#!/usr/bin/env python3
"""
Samples that hold two viruses: can the per-read votes of a tree tell both?

Built from the per-read evaluation records (results/eval*/*.npz), so no network
is run. The test genomes of a record are split in two halves, so that no
genome has specimens in both.

  calibration half  pure specimens. They give each species' leak: the shares
                    of its reads that are voted to every other species. The
                    detection threshold is the smallest share of a specimen's
                    votes such that a species reported at or above it is wrong
                    at most --false_calls times per pure specimen on average.
  mixing half       a mixed sample is --reads reads drawn from two specimens
                    of different species, a share f of them from the minor
                    one. A species is reported when its share of the votes
                    reaches the threshold.

Two detectors are compared. The plain one thresholds the vote shares. The
leak-corrected one takes the species with the most votes, subtracts from every
other species the votes that species is expected to leak to it, and repeats on
what is left while the strongest remaining species reaches the threshold. Its
threshold is calibrated on pure specimens whose leak profile is computed from
the other genomes of their species.

Reported per record and per minor share f: how often the minor and the major
species are reported, the number of wrong species reported per sample, and the
error of the minor species' estimated share; separately for pairs within one
family and pairs from different families.

    python src/mixed_samples.py --eval_dir results/eval --out results/mixed.csv
"""

import argparse
import csv
import glob
import os

import numpy as np

from analyse_eval import load, tag

SHARES = [0.5, 0.2, 0.1, 0.05, 0.02, 0.01]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--eval_dir", default="results/eval")
    parser.add_argument("--out", default="results/mixed.csv")
    parser.add_argument("--index", default="data/encoded/index.csv", help="specimen table of the encoded reads")
    parser.add_argument("--reads", type=int, default=2000)
    parser.add_argument("--samples", type=int, default=2000, help="mixed samples per minor share and pair kind")
    parser.add_argument("--false_calls", type=float, default=0.05)
    args = parser.parse_args()

    with open(args.index) as handle:
        accession = [row["accession"] for row in csv.DictReader(handle)]
    rows = []
    for path in sorted(glob.glob(os.path.join(args.eval_dir, "*.npz"))):
        record = load(path)
        rng = np.random.default_rng(0)
        pred, truth = record["hard"][:, 2].astype(np.int64), record["truth"].astype(np.int64)
        classes = len(record["names"]["species"])
        ids, inverse = np.unique(record["specimen"], return_inverse=True)
        species = np.zeros(len(ids), np.int64)
        family = np.zeros(len(ids), np.int64)
        species[inverse], family[inverse] = truth[:, 2], truth[:, 1]
        order = np.argsort(inverse, kind="stable")
        bounds = np.searchsorted(inverse[order], np.arange(len(ids) + 1))
        reads_of = [pred[order[bounds[i]:bounds[i + 1]]] for i in range(len(ids))]

        genome = np.array([accession[i] for i in ids])
        genomes = rng.permutation(np.unique(genome))
        in_calibration = np.isin(genome, genomes[:len(genomes) // 2])
        calibration, mixing = np.nonzero(in_calibration)[0], np.nonzero(~in_calibration)[0]

        # ---- leak profiles and thresholds from pure specimens ----
        shares = np.stack([np.bincount(rng.choice(reads_of[i], args.reads, replace=len(reads_of[i]) < args.reads),
                                       minlength=classes) / args.reads for i in calibration])
        own = species[calibration]
        total = np.zeros((classes, classes))
        count = np.zeros(classes)
        np.add.at(total, own, shares)
        np.add.at(count, own, 1)

        def relative_leak(profile, s):
            """Votes leaked to every species per vote kept by species s."""
            out = profile / max(profile[s], 1e-9)
            out[s] = 0.0
            return out

        leak = np.stack([relative_leak(total[s] / count[s], s) if count[s] else np.zeros(classes)
                         for s in range(classes)])
        plain = shares.copy()
        plain[np.arange(len(calibration)), own] = 0.0                            # wrong species only
        corrected = np.zeros_like(shares)
        cal_genome = genome[calibration]
        for row, s in enumerate(own):                                            # profile from the species' other genomes
            others = (own == s) & (cal_genome != cal_genome[row])
            rest = relative_leak(shares[others].mean(0), s) if others.any() else np.zeros(classes)
            corrected[row] = shares[row] - shares[row, s] * rest
            corrected[row, s] = 0.0

        def calibrate(wrong_shares):
            threshold = 1.0
            for value in np.unique(wrong_shares)[::-1]:                          # lower the threshold while it holds
                if value <= 0 or (wrong_shares >= value).sum() / len(calibration) > args.false_calls:
                    break
                threshold = float(value)
            return threshold

        thresholds = {"plain": calibrate(plain), "leak-corrected": calibrate(corrected)}

        # ---- mixed samples ----
        same_family = {}
        for i in mixing:
            same_family.setdefault(int(family[i]), []).append(int(i))
        for kind in ("same family", "different families"):
            for share in SHARES:
                tally = {name: np.zeros(3) for name in thresholds}             # minor, major, wrong
                error = made = 0
                n_minor = max(1, round(share * args.reads))
                attempts = 0
                while made < args.samples and attempts < 50 * args.samples:
                    attempts += 1
                    a = int(rng.choice(mixing))
                    if kind == "same family":
                        pool = [i for i in same_family[int(family[a])] if species[i] != species[a]]
                        if not pool:
                            continue
                        b = int(rng.choice(pool))
                    else:
                        b = int(rng.choice(mixing))
                        if family[b] == family[a]:
                            continue
                    votes = np.bincount(np.concatenate([
                        rng.choice(reads_of[a], args.reads - n_minor, replace=len(reads_of[a]) < args.reads - n_minor),
                        rng.choice(reads_of[b], n_minor, replace=len(reads_of[b]) < n_minor)]), minlength=classes)
                    share_of = votes / args.reads
                    found = {"plain": share_of >= thresholds["plain"], "leak-corrected": np.zeros(classes, bool)}
                    # Peel: take the strongest remaining species, remove the votes it leaks, repeat.
                    residual = share_of.copy()
                    for _ in range(4):
                        lead = int(np.where(found["leak-corrected"], -1.0, residual).argmax())
                        if residual[lead] < thresholds["leak-corrected"] and found["leak-corrected"].any():
                            break
                        found["leak-corrected"][lead] = True
                        residual = residual - residual[lead] * leak[lead]
                    for name, hit in found.items():
                        tally[name] += (hit[species[b]], hit[species[a]],
                                        hit.sum() - hit[species[a]] - hit[species[b]])
                    error += abs(share_of[species[b]] - n_minor / args.reads)
                    made += 1
                for name in thresholds if made else ():
                    rows.append({"network": tag(record["meta"]), "bits": record["meta"]["bits"],
                                 "fold": record["meta"]["fold"], "seed": record["meta"]["seed"],
                                 "detector": name, "threshold": round(thresholds[name], 5), "pairs": kind,
                                 "minor_share": share, "samples": made,
                                 "minor_reported": round(tally[name][0] / made, 4),
                                 "major_reported": round(tally[name][1] / made, 4),
                                 "wrong_species_per_sample": round(tally[name][2] / made, 4),
                                 "minor_share_error": round(error / made, 5)})
        print(f"{tag(record['meta'])}: thresholds {thresholds}", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.out}: {len(rows)} rows")


if __name__ == "__main__":
    main()
