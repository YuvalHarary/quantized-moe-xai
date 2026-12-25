#!/usr/bin/env python3
"""
Is the closest genome of another fold of the same species?

src/containment.py compares a genome only with the genomes of its own species. This script compares every genome with
every genome of the four other folds, of any species, and writes for each genome

  same_containment   the largest share of its 21-mers found in one same-species genome of another fold (the value of
                     results/containment.csv; the script checks that it reproduces that file)
  other_containment  the largest share found in one genome of another species in another fold, with that genome and
                     its species
  closest            "same" if same_containment is larger, "other" if other_containment is larger, "tie" if equal

Containment of A in B = number of canonical 21-mers shared by A and B / number of distinct canonical 21-mers of A, as
in src/containment.py.

    python src/containment_any_species.py --out results/containment_any_species.csv

CPU only; about a minute and 3 GB of memory for the 2,246 genomes of the main dataset.
"""

import argparse
import csv
import os

import numpy as np

from containment import kmer_set, read_fasta


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--containment", default="results/containment.csv", help="checked against, if present")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    with open(args.genome_manifest, newline="") as handle:
        genomes = list(csv.DictReader(handle))
    sets = [kmer_set(read_fasta(row["fasta_path"]), True) for row in genomes]
    fold = np.array([int(row["fold"]) for row in genomes])
    species = np.array([row["species"] for row in genomes])

    # All 21-mers of all genomes, sorted, each with the genome that holds it.
    values = np.concatenate(sets)
    owner = np.concatenate([np.full(len(s), i, dtype=np.int32) for i, s in enumerate(sets)])
    order = np.argsort(values, kind="stable")
    values, owner = values[order], owner[order]
    print(f"{len(genomes)} genomes, {len(values)} 21-mers, {len(np.unique(values))} distinct", flush=True)

    rows = []
    for i, row in enumerate(genomes):
        ka = sets[i]
        left = np.searchsorted(values, ka, side="left")
        count = np.searchsorted(values, ka, side="right") - left
        # the genomes that hold each 21-mer of this genome: the ranges [left, left + count) laid end to end
        index = np.repeat(left - (np.cumsum(count) - count), count) + np.arange(int(count.sum()))
        share = np.bincount(owner[index], minlength=len(genomes)) / max(len(ka), 1)
        elsewhere = fold != fold[i]
        same = np.where(elsewhere & (species == species[i]), share, -1.0)
        other = np.where(elsewhere & (species != species[i]), share, -1.0)
        s, o = int(same.argmax()), int(other.argmax())
        has_same = same[s] >= 0
        closest = "other" if not has_same or other[o] > same[s] else "tie" if other[o] == same[s] else "same"
        rows.append({"accession": row["accession"], "species": row["species"], "family": row["family"],
                     "genus": row["genus"], "fold": row["fold"], "kmers": len(ka),
                     "same_containment": f"{same[s]:.6f}" if has_same else "",
                     "same_accession": genomes[s]["accession"] if has_same else "",
                     "other_containment": f"{other[o]:.6f}",
                     "other_accession": genomes[o]["accession"], "other_species": genomes[o]["species"],
                     "other_family": genomes[o]["family"], "other_genus": genomes[o]["genus"],
                     "closest": closest})

    if os.path.exists(args.containment):
        with open(args.containment, newline="") as handle:
            stored = {r["accession"]: r["containment"] for r in csv.DictReader(handle)}
        differ = sum(stored[r["accession"]] != r["same_containment"] for r in rows)
        print(f"same-species containment differs from {args.containment} for {differ} of {len(rows)} genomes")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    same = np.array([float(r["same_containment"] or -1) for r in rows])
    other = np.array([float(r["other_containment"]) for r in rows])
    for name, part in (("below 0.5", same < 0.5), ("0.5 to below 0.99", (same >= 0.5) & (same < 0.99)),
                       ("0.99 and above", same >= 0.99)):
        print(f"{name}: {part.sum()} genomes; another species at least as close: {(other >= same)[part].sum()}; "
              f"another species with containment of at least 0.5: {(other >= 0.5)[part].sum()}, "
              f"of at least 0.1: {(other >= 0.1)[part].sum()}; median containment in another species "
              f"{np.median(other[part]):.4f}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
