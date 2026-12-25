#!/usr/bin/env python3
"""
Kraken2 on the same genomes and the same reads as the tree, for one fold.

The Kraken2 database is built from exactly the genomes the tree may learn
from, every genome outside the test fold, so neither method has seen a test
genome. The test reads are the simulated reads of the test fold, each mate
classified on its own, as the tree classifies them.

Kraken2 assigns a read to a node of the NCBI taxonomy, which may be the
species, something below it, or an ancestor when the read's k-mers are shared;
it may also leave the read unclassified. A read counts as correct at the
species level when its assignment is the true species or lies below it, and at
the family level when the assignment lies in the true family. Two per-read
figures are reported, because Kraken2 can abstain and the tree cannot:
  strict   unclassified reads and assignments above the level count as errors
  lenient  accuracy among the reads Kraken2 assigned at or below the level
The specimen figure is the majority vote over a specimen's reads, strict (an
unclassified read is a vote for nothing) and lenient (votes of assigned reads).

    python src/kraken2_baseline.py --fold 0 --threads 48
"""

import argparse
import collections
import csv
import json
import os
import subprocess
import time


def load_taxonomy(path):
    parent, rank = {}, {}
    with open(os.path.join(path, "nodes.dmp")) as handle:
        for line in handle:
            parts = line.split("\t|\t")
            parent[int(parts[0])] = int(parts[1])
            rank[int(parts[0])] = parts[2]
    return parent, rank


def lineage(taxid, parent):
    out = []
    while taxid in parent and taxid not in out:
        out.append(taxid)
        if parent[taxid] == taxid:
            break
        taxid = parent[taxid]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--specimen_manifest", default="data/manifests/specimen_manifest.csv")
    parser.add_argument("--work", default="data/kraken2")
    parser.add_argument("--taxonomy", default="data/kraken2/taxonomy")
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--out", default=None)
    parser.add_argument("--train_only", action="store_true",
                        help="build the database from the training folds alone (without the validation fold), "
                             "the genomes whose reads the tree's weights were fitted to, and stop; used for "
                             "the external test on sequenced reads")
    parser.add_argument("--max_db_kb", type=int, default=0,
                        help="cap the hash table of the database at this many kB (kraken2-build --max-db-size), "
                             "for a comparison at the memory of the tree; 0: no cap")
    args = parser.parse_args()
    cap = f"_cap{args.max_db_kb}kB" if args.max_db_kb else ""
    out_path = args.out or f"results/kraken2{cap}_fold{args.fold}.json"

    with open(args.genome_manifest) as handle:
        genomes = list(csv.DictReader(handle))
    species_taxid = {g["species"]: int(g["species_tax_id"]) for g in genomes}
    parent, rank = load_taxonomy(args.taxonomy)

    # The family of a species, as a taxonomy node: the ancestor of rank "family".
    family_taxid = {}
    for name, taxid in species_taxid.items():
        family_taxid[name] = next((t for t in lineage(taxid, parent) if rank.get(t) == "family"), None)

    # ---- database from the genomes outside the test fold ----
    left_out = {args.fold, (args.fold + 1) % 5} if args.train_only else {args.fold}
    db = os.path.join(args.work, (f"db_train_fold{args.fold}" if args.train_only else f"db_fold{args.fold}") + cap)
    timings = {}
    if not os.path.exists(os.path.join(db, "hash.k2d")):
        os.makedirs(os.path.join(db, "taxonomy"), exist_ok=True)
        for name in ("nodes.dmp", "names.dmp"):
            target = os.path.join(db, "taxonomy", name)
            if not os.path.exists(target):
                os.symlink(os.path.abspath(os.path.join(args.taxonomy, name)), target)
        library = db + "_library.fa"
        with open(library, "w") as out:
            for g in genomes:
                if int(g["fold"]) in left_out:
                    continue
                with open(g["fasta_path"]) as fasta:
                    lines = fasta.read().splitlines()
                out.write(f">{g['accession']}|kraken:taxid|{g['species_tax_id']}\n" + "\n".join(lines[1:]) + "\n")
        t0 = time.time()
        subprocess.run(["kraken2-build", "--add-to-library", library, "--db", db, "--no-masking"], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        limit = ["--max-db-size", str(args.max_db_kb * 1000)] if args.max_db_kb else []
        built = subprocess.run(["kraken2-build", "--build", "--db", db, "--threads", str(args.threads)] + limit,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if built.returncode:
            raise SystemExit(f"kraken2-build failed:\n{built.stdout[-2000:]}")
        timings["build_seconds"] = time.time() - t0
    db_bytes = sum(os.path.getsize(os.path.join(db, f)) for f in ("hash.k2d", "opts.k2d", "taxo.k2d"))
    if args.train_only:
        print(f"{db}: {db_bytes / 1e6:.1f} MB")
        return

    # ---- classify the test reads ----
    with open(args.specimen_manifest) as handle:
        specimens = [s for s in csv.DictReader(handle) if int(s["fold"]) == args.fold]
    reads_file = os.path.join(args.work, f"test_fold{args.fold}.fq")
    if not os.path.exists(reads_file):
        with open(reads_file, "w") as out:
            for index, s in enumerate(specimens):
                for mate, path in (("1", s["r1_path"]), ("2", s["r2_path"])):
                    with open(path) as fastq:
                        for line_number, line in enumerate(fastq):
                            # The specimen's index goes in front of the read name.
                            out.write(f"@s{index}_{mate}_{line[1:]}" if line_number % 4 == 0 else line)
    assigned = os.path.join(args.work, f"assigned_fold{args.fold}{cap}.tsv")
    t0 = time.time()
    subprocess.run(["kraken2", "--db", db, "--threads", str(args.threads), "--output", assigned, reads_file],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    timings["classify_seconds"] = time.time() - t0

    # ---- score ----
    below_cache = {}

    def at_or_below(taxid, target):
        key = (taxid, target)
        if key not in below_cache:
            below_cache[key] = target in lineage(taxid, parent)
        return below_cache[key]

    totals = collections.Counter()
    votes = [collections.Counter() for _ in specimens]
    fam_votes = [collections.Counter() for _ in specimens]
    with open(assigned) as handle:
        for line in handle:
            status, name, taxid = line.split("\t")[:3]
            index = int(name[1:name.index("_")])
            s = specimens[index]
            true_species, true_family = species_taxid[s["species"]], family_taxid[s["species"]]
            totals["reads"] += 1
            if status != "C":
                continue
            taxid = int(taxid)
            totals["classified"] += 1
            path = lineage(taxid, parent)
            species_level = next((t for t in path if rank.get(t) == "species"), None)
            family_level = next((t for t in path if rank.get(t) == "family"), None)
            if species_level is not None:
                totals["assigned_species"] += 1
                totals["correct_species"] += species_level == true_species
                votes[index][species_level] += 1
            if family_level is not None:
                totals["assigned_family"] += 1
                totals["correct_family"] += family_level == true_family
                fam_votes[index][family_level] += 1

    reads_per_specimen = totals["reads"] / len(specimens)
    spec = collections.Counter()
    for index, s in enumerate(specimens):
        true_species, true_family = species_taxid[s["species"]], family_taxid[s["species"]]
        for level, counter, truth in (("species", votes[index], true_species), ("family", fam_votes[index], true_family)):
            if counter:
                best, count = counter.most_common(1)[0]
                spec[f"{level}_lenient"] += best == truth
                # strict: the unassigned reads are a block of votes for nothing
                spec[f"{level}_strict"] += best == truth and count > reads_per_specimen - sum(counter.values())
    n = totals["reads"]
    result = {
        "fold": args.fold, "max_db_kb": args.max_db_kb, "reads": n, "specimens": len(specimens), "database_megabytes": db_bytes / 1e6,
        "training_genomes": sum(int(g["fold"]) != args.fold for g in genomes), **timings,
        "unclassified": 1 - totals["classified"] / n,
        "per_read": {"species_strict": totals["correct_species"] / n,
                     "species_lenient": totals["correct_species"] / max(totals["assigned_species"], 1),
                     "assigned_at_species": totals["assigned_species"] / n,
                     "family_strict": totals["correct_family"] / n,
                     "family_lenient": totals["correct_family"] / max(totals["assigned_family"], 1)},
        "per_specimen": {key: value / len(specimens) for key, value in spec.items()},
        "reads_per_second": n / timings["classify_seconds"], "threads": args.threads,
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as handle:
        json.dump(result, handle, indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
