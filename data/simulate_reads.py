#!/usr/bin/env python3
"""
Simulate Illumina reads from every genome of the genome manifest.

Each genome yields --replicates independent specimens. A specimen is one ART
run of --pairs 150 bp read pairs, so every specimen carries the same number of
reads whatever the length of its genome: a fixed sequencing budget per
specimen, which keeps the per-specimen majority vote comparable between a
3 kb and a 200 kb virus.

Folds are inherited from the genome, never assigned per specimen or per read:
all specimens of a genome sit in that genome's fold.

Writes data/reads/<accession>/rep<r>_{1,2}.fq and the specimen manifest.
"""

import argparse
import csv
import multiprocessing as mp
import os
import subprocess
import sys


def simulate(job):
    fasta, prefix, pairs, read_length, profile, seed = job
    if os.path.exists(prefix + "1.fq") and os.path.exists(prefix + "2.fq"):
        return prefix, True
    os.makedirs(os.path.dirname(prefix), exist_ok=True)
    cmd = ["art_illumina", "-ss", profile, "-i", fasta, "-p",
           "-l", str(read_length), "-c", str(pairs),
           "-m", str(2 * read_length), "-s", "10",
           "-rs", str(seed), "-o", prefix, "-na", "-q"]
    done = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    ok = done.returncode == 0 and os.path.exists(prefix + "1.fq")
    if not ok:
        sys.stderr.write(f"ART failed for {fasta}: {done.stderr[-300:]}\n")
    return prefix, ok


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--reads_dir", default="data/reads")
    parser.add_argument("--specimen_manifest", default="data/manifests/specimen_manifest.csv")
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=2000, help="read pairs per specimen")
    parser.add_argument("--read_length", type=int, default=150)
    parser.add_argument("--profile", default="HS25")
    parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    args = parser.parse_args()

    with open(args.genome_manifest) as handle:
        genomes = list(csv.DictReader(handle))

    jobs, specimens = [], []
    for g_index, genome in enumerate(genomes):
        for rep in range(args.replicates):
            prefix = os.path.join(args.reads_dir, genome["accession"], f"rep{rep}_")
            # The seed is a function of the genome's position and the replicate only.
            jobs.append((genome["fasta_path"], prefix, args.pairs, args.read_length,
                         args.profile, 1000 * (g_index + 1) + rep))
            specimens.append({**{k: genome[k] for k in (
                "order", "order_idx", "family", "family_idx", "genus", "genus_idx",
                "species", "species_idx", "isolate_idx", "fold", "accession")},
                "replicate": rep, "r1_path": prefix + "1.fq", "r2_path": prefix + "2.fq"})

    with mp.Pool(args.workers) as pool:
        results = dict(pool.imap_unordered(simulate, jobs, chunksize=4))
    failed = [p for p, ok in results.items() if not ok]

    kept = [s for s in specimens if results.get(s["r1_path"][:-4], False)]
    with open(args.specimen_manifest, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(specimens[0].keys()))
        writer.writeheader()
        writer.writerows(kept)
    print(f"specimens written: {len(kept)} of {len(specimens)}; failed runs: {len(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
