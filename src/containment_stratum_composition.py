#!/usr/bin/env python3
"""
Why is the stratum with the highest containment classified worse than the middle one?

Reads the table of src/containment_closest_accuracy.py (one row per test specimen and model) and writes, for one model,

  --out          per family and stratum: genomes, their share of the stratum, reads correct, specimens correct
  --errors_out   the wrongly classified specimens of each stratum by labeled and voted species

and prints: the strata split by the largest containment in a genome of another species; the accuracy that the middle
stratum would have with the family mix and with the species mix of the highest stratum (each family or species at its
accuracy in the middle stratum, weighted by its reads in the highest stratum); and the species that are in both strata.

    python src/containment_stratum_composition.py --model eval_h64x32 --bits 4 \
        --out results/containment_stratum_families.csv --errors_out results/containment_stratum_errors.csv

CPU only, a few seconds. For Kraken2: --model kraken2 --bits "".
"""

import argparse
import collections
import csv
import os

import numpy as np


def accuracy(part):
    """Genomes, specimens, reads correct (pooled), specimens correct, wrong specimens."""
    reads = sum(r["reads"] for r in part)
    return (len({r["accession"] for r in part}), len(part),
            sum(r["reads_correct"] for r in part) / reads if reads else float("nan"),
            float(np.mean([r["vote_correct"] for r in part])) if part else float("nan"),
            sum(1 - r["vote_correct"] for r in part))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--specimens", default="results/containment_closest_specimens.csv")
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--model", default="eval_h64x32")
    parser.add_argument("--bits", default="4")
    parser.add_argument("--out", required=True)
    parser.add_argument("--errors_out", default=None)
    args = parser.parse_args()

    with open(args.genome_manifest, newline="") as handle:
        genome = {row["accession"]: row for row in csv.DictReader(handle)}
    with open(args.specimens, newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["run"].split("/")[0] == args.model and r["bits"] == args.bits]
    for r in rows:
        for key in ("reads", "reads_correct", "vote_correct"):
            r[key] = int(r[key])
        r["other"] = float(r["other_containment"])
        r["family"] = genome[r["accession"]]["family"]
    names = list(dict.fromkeys(r["stratum"] for r in sorted(rows, key=lambda r: float(r["same_containment"] or 0))))
    low, middle, high = names
    of = {name: [r for r in rows if r["stratum"] == name] for name in names}

    print(f"{args.model}, {args.bits or '-'} bit: {len(rows)} specimens of {len({r['accession'] for r in rows})} genomes")
    for name in names:
        g, s, reads, specimens, wrong = accuracy(of[name])
        lengths = [int(genome[a]["length"]) for a in {r["accession"] for r in of[name]}]
        print(f"{name}: {g} genomes, {s} specimens, reads {100 * reads:.1f}%, specimens {100 * specimens:.1f}% "
              f"({wrong} wrong); median genome length {int(np.median(lengths))}, "
              f"{100 * np.mean(np.array(lengths) > 100000):.1f}% above 100 kb; closest genome of another species "
              f"for {len({r['accession'] for r in of[name] if r['closest'] != 'same'})} genomes")
        for a, b in ((0, 0.01), (0.01, 0.1), (0.1, 0.5), (0.5, 2)):
            g, s, reads, specimens, wrong = accuracy([r for r in of[name] if a <= r["other"] < b])
            print(f"    containment in another species {a:g} to {min(b, 1):g}: {g} genomes, {s} specimens, "
                  f"reads {100 * reads:.1f}%, specimens {100 * specimens:.1f}% ({wrong} wrong)")

    table = []
    for key in ("family", "species"):
        groups = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in rows:
            groups[r[key]][r["stratum"]].append(r)
        both = [k for k in groups if groups[k][middle] and groups[k][high]]
        weight = np.array([sum(r["reads"] for r in groups[k][high]) for k in both], float)
        in_high = np.array([accuracy(groups[k][high])[2] for k in both])
        in_middle = np.array([accuracy(groups[k][middle])[2] for k in both])
        covered = weight.sum() / sum(r["reads"] for r in of[high])
        n = len([k for k in groups if groups[k][high]])
        print(f"by {key}: {len(both)} of {n} in the highest stratum are also in the middle one "
              f"({100 * covered:.1f}% of the reads of the highest stratum). Reads correct, weighted by the reads of "
              f"the highest stratum: {100 * np.average(in_high, weights=weight):.1f}% in the highest stratum, "
              f"{100 * np.average(in_middle, weights=weight):.1f}% in the middle one; higher in the highest stratum "
              f"for {(in_high > in_middle).sum()} of {len(both)}")
        if key == "family":
            totals = {name: len({r["accession"] for r in of[name]}) for name in names}
            for family in sorted(groups, key=lambda f: -len({r["accession"] for r in groups[f][high]})):
                for name in names:
                    g, s, reads, specimens, wrong = accuracy(groups[family][name])
                    if s:
                        table.append({"model": args.model, "bits": args.bits, "family": family, "stratum": name,
                                      "genomes": g, "share_of_stratum": round(g / totals[name], 4), "specimens": s,
                                      "reads_correct": round(reads, 4), "specimens_correct": round(specimens, 4),
                                      "specimens_wrong": wrong,
                                      "mean_genome_length": int(np.mean([int(genome[a]["length"]) for a in
                                                                         {r["accession"] for r in groups[family][name]}]))})
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

    errors = collections.defaultdict(list)
    for r in rows:
        if not r["vote_correct"]:
            errors[(r["stratum"], r["species"], r["voted_species"])].append(r)
    listed = [{"model": args.model, "bits": args.bits, "stratum": stratum, "species": species, "voted_species": voted,
               "specimens": len(part), "genomes": len({r["accession"] for r in part}),
               "folds": " ".join(sorted({r["fold"] for r in part})),
               "other_containment_min": min(r["other"] for r in part),
               "other_containment_max": max(r["other"] for r in part),
               "closest_other_species": "; ".join(sorted({r["other_species"] for r in part}))}
              for (stratum, species, voted), part in sorted(errors.items(), key=lambda kv: (names.index(kv[0][0]), -len(kv[1])))]
    for row in listed:
        if row["stratum"] == high:
            print(f"wrong in {high}: {row['species']} voted {row['voted_species']}: {row['specimens']} specimens of "
                  f"{row['genomes']} genomes")
    if args.errors_out and listed:
        with open(args.errors_out, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(listed[0]))
            writer.writeheader()
            writer.writerows(listed)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
