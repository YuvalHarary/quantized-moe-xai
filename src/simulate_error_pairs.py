#!/usr/bin/env python3
"""
Read pairs for the stability test: each read with and without the errors of
the read simulator.

The reads of the dataset come from ART with the error profile of the Illumina
HiSeq 2500 (data/simulate_reads.py). ART can also write every simulated read
without its errors (option -ef), and it can scale the error rate of a profile
by shifting the quality scores (options -qs and -qs2: a shift of -10 multiplies
the substitution probability of every base by ten). This script runs ART on
test genomes with both options and stores, for each chosen read, the
error-free sequence and the sequence with the simulator's errors at every
quality shift. The errors keep the shape of the profile: they depend on the
position in the read and on the base, and include insertions and deletions.

For each species, two genomes of the fold are taken (the same genome twice if
the fold holds one), a first read from one and a second read from the other.
Reads are stored in the orientation in which they are sequenced.

    python src/simulate_error_pairs.py --fold 0 --shifts 0 -9 -17 --out results/error_pairs/fold0.tsv
"""

import argparse
import csv
import os
import re
import subprocess
import sys
import tempfile

COMPLEMENT = str.maketrans("ACGTN", "TGCAN")
CIGAR = re.compile(r"(\d+)([=XIDMSH])")


def records(path):
    """First and second reads of a SAM file of ART, in file order: (name, flag, cigar, sequence)."""
    out = []
    with open(path) as handle:
        for line in handle:
            if line.startswith("@"):
                continue
            f = line.rstrip("\n").split("\t")
            out.append((f[0], int(f[1]), f[5], f[9]))
    return out


def sequenced(flag, sequence):
    """The read as the instrument reports it: SAM stores a reverse-strand read reverse-complemented."""
    return sequence.translate(COMPLEMENT)[::-1] if flag & 16 else sequence


def simulate(fasta, shift, seed, profile, pairs, workdir):
    prefix = os.path.join(workdir, "r")
    cmd = ["art_illumina", "-ss", profile, "-i", fasta, "-p", "-l", "150", "-c", str(pairs),
           "-m", "300", "-s", "10", "-rs", str(seed), "-o", prefix, "-na", "-q", "-sam", "-ef",
           "-qs", str(shift), "-qs2", str(shift)]
    done = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"ART failed for {fasta}: {done.stderr[-300:]}")
    noisy, clean = records(prefix + ".sam"), records(prefix + "_errFree.sam")
    for name in os.listdir(workdir):
        os.remove(os.path.join(workdir, name))
    return noisy, clean


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--shifts", type=int, nargs="+", default=[0])
    parser.add_argument("--profile", default="HS25")
    parser.add_argument("--per_species", type=int, default=2)
    parser.add_argument("--species", type=int, default=0, help="use only the first N species (0: all)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    with open(args.genome_manifest) as handle:
        genomes = [row for row in csv.DictReader(handle) if int(row["fold"]) == args.fold]
    by_species = {}
    for row in genomes:
        by_species.setdefault(int(row["species_idx"]), []).append(row)
    chosen = []
    for species in sorted(by_species):
        rows = sorted(by_species[species], key=lambda r: int(r["isolate_idx"]))
        for k in range(args.per_species):
            chosen.append((species, k, rows[k % len(rows)]))
    if args.species:
        chosen = [c for c in chosen if c[0] < args.species]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    totals = {shift: {"bases": 0, "substitutions": 0, "indel_reads": 0, "reads": 0, "same_clean": 0} for shift in args.shifts}
    with open(args.out, "w", newline="") as handle, tempfile.TemporaryDirectory() as workdir:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["pair", "species_idx", "accession", "mate", "shift", "substitutions", "insertions",
                         "deletions", "clean", "noisy"])
        for pair, (species, k, row) in enumerate(chosen):
            seed = 7919 * (pair + 1)
            first_clean = None
            for shift in args.shifts:
                noisy, clean = simulate(row["fasta_path"], shift, seed, args.profile, 4, workdir)
                # k even: the first read of the first pair; k odd: its second read
                index = next(i for i, rec in enumerate(noisy) if bool(rec[1] & 128) == bool(k % 2))
                name, flag, cigar, noisy_seq = noisy[index]
                c_name, c_flag, _, clean_seq = clean[index]
                if (name, flag & 0xD0) != (c_name, c_flag & 0xD0):
                    raise RuntimeError(f"records of {row['accession']} do not pair: {name} {c_name}")
                ops = {"X": 0, "I": 0, "D": 0}
                for count, op in CIGAR.findall(cigar):
                    if op in ops:
                        ops[op] += int(count)
                clean_seq, noisy_seq = sequenced(flag, clean_seq), sequenced(flag, noisy_seq)
                if first_clean is None:
                    first_clean = clean_seq
                stats = totals[shift]
                stats["reads"] += 1
                stats["bases"] += len(noisy_seq)
                stats["substitutions"] += ops["X"]
                stats["indel_reads"] += bool(ops["I"] or ops["D"])
                stats["same_clean"] += clean_seq == first_clean
                writer.writerow([pair, species, row["accession"], 1 + k % 2, shift, ops["X"], ops["I"], ops["D"],
                                 clean_seq, noisy_seq])
    for shift, stats in totals.items():
        print(f"shift {shift:4d}: {stats['reads']} reads, substitution rate "
              f"{100 * stats['substitutions'] / max(stats['bases'], 1):.3f}%, reads with an insertion or deletion "
              f"{100 * stats['indel_reads'] / max(stats['reads'], 1):.1f}%, same error-free read as the first shift "
              f"{stats['same_clean']}/{stats['reads']}", file=sys.stderr)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
