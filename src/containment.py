#!/usr/bin/env python3
"""
How close is each genome to a genome of its species in another fold?

The folds separate genomes, not lineages: a test genome may have a close relative among the training genomes.
For every genome, this script finds the same-species genome of another fold that contains the largest share of its
21-mers (containment of A in B = number of 21-mers shared by A and B / number of distinct 21-mers of A) and writes that
share, the genome that gives it, and the fold of that genome.

    python src/containment.py --out results/containment.csv

A 21-mer and its reverse complement count as one (canonical 21-mers; --forward reads the strand of the file only).
Windows with a base other than A, C, G, T are skipped. The paper reports, for all 2,246 genomes, the share with a
containment of at least 0.99 (10.6%) and of at least 0.5 (74%); the script prints both (canonical: 10.6% and 74.2%,
forward strand only: 10.2% and 74.0%).
"""

import argparse
import csv
import os
from collections import defaultdict

import numpy as np

K = 21
LOOKUP = np.full(256, -1, dtype=np.int8)
for base, code in zip("ACGT", range(4)):
    LOOKUP[ord(base)] = code
    LOOKUP[ord(base.lower())] = code


def read_fasta(path):
    parts = []
    with open(path) as handle:
        for line in handle:
            if not line.startswith(">"):
                parts.append(line.strip())
    return "".join(parts).encode("ascii")


def kmer_set(sequence, canonical):
    """Distinct 21-mers of a sequence, as sorted int64 values (two bits per base)."""
    codes = LOOKUP[np.frombuffer(sequence, dtype=np.uint8)]
    n = len(codes) - K + 1
    if n <= 0:
        return np.zeros(0, dtype=np.int64)
    bad = np.concatenate([[0], np.cumsum(codes < 0)])
    ok = (bad[K:K + n] - bad[:n]) == 0
    safe = np.where(codes < 0, 0, codes).astype(np.int64)
    forward = np.zeros(n, dtype=np.int64)
    for i in range(K):
        forward = (forward << 2) | safe[i:i + n]
    values = forward
    if canonical:
        reverse = np.zeros(n, dtype=np.int64)
        for i in range(K):
            reverse = reverse | ((3 - safe[i:i + n]) << (2 * i))
        values = np.minimum(forward, reverse)
    return np.unique(values[ok])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--forward", action="store_true", help="do not merge a 21-mer with its reverse complement")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    with open(args.genome_manifest, newline="") as handle:
        genomes = list(csv.DictReader(handle))
    kmers = {}
    for row in genomes:
        kmers[row["accession"]] = kmer_set(read_fasta(row["fasta_path"]), not args.forward)
    by_species = defaultdict(list)
    for row in genomes:
        by_species[row["species"]].append(row)

    rows = []
    for species, members in by_species.items():
        for a in members:
            ka = kmers[a["accession"]]
            best, best_row = -1.0, None
            for b in members:
                if b["fold"] == a["fold"]:
                    continue
                share = np.isin(ka, kmers[b["accession"]], assume_unique=True).mean() if len(ka) else 0.0
                if share > best:
                    best, best_row = share, b
            rows.append({"accession": a["accession"], "species": species, "fold": a["fold"], "length": a["length"],
                         "kmers": len(ka),
                         "containment": f"{best:.6f}" if best_row is not None else "",
                         "best_accession": best_row["accession"] if best_row is not None else "",
                         "best_fold": best_row["fold"] if best_row is not None else ""})
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    values = np.array([float(r["containment"]) if r["containment"] != "" else -1.0 for r in rows])
    print(f"{len(rows)} genomes; with a same-species genome in another fold: {(values >= 0).sum()}")
    for threshold in (0.99, 0.9, 0.5):
        print(f"containment >= {threshold}: {100 * (values >= threshold).mean():.1f}% of all genomes")
    print(f"containment < 0.5 or no relative: {100 * (values < 0.5).mean():.1f}%")


if __name__ == "__main__":
    main()
