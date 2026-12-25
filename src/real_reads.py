#!/usr/bin/env python3
"""
The trained trees on real sequenced reads (public Illumina runs, data/fetch_sra.py).

A real run differs from a simulated specimen in three ways: its reads carry the
errors and biases of a real instrument and library, its virus is an isolate
nobody chose, and most importantly it also holds reads that are not the virus
at all (host, bacteria, adapters). The tree has no way to say "none of my
species", so every such read still gets a species. Only the run has a label.

Each read is cropped to its first 150 bases, the length the trees were trained
on; shorter reads are dropped. For every run and every tree the script reports

  all reads        the species with the most votes, and the share of reads
                   voted to the true species and the true family
  confident reads  the same over reads whose path probability (product of the
                   three gate probabilities) is at least --confidence
  enrichment       the species whose share of votes is highest relative to its
                   median share in the other runs; background reads vote the
                   same way in every run, so their votes cancel
  reject root      when the tree has a root with a "not a virus" class
                   (src/reject_root.py): the vote of the reads it does not
                   reject, and how many viral and other reads it rejects
  viral reads      accuracy on the reads Kraken2 assigns to the true species
                   (a reference set of reads that really are the virus; it
                   favours reads that are easy for Kraken2)

A run in which Kraken2 finds fewer than 50 reads of the labelled species among
the reads taken holds no detectable virus; the "detectable" figures leave such
runs out, for every method.

Kraken2 is run on the same cropped reads with the database of the same fold,
which also gives the share of each run that is recognizably the virus.

    python src/real_reads.py --checkpoints checkpoints/a.pt checkpoints/b.pt \
        --kraken_db data/kraken2/db_fold0 --out results/real_reads.json
"""

import argparse
import collections
import csv
import json
import os
import subprocess

import numpy as np
import torch

from encode_reads import encode_sequences, read_fastq
from explain import load_tree
from kraken2_baseline import lineage, load_taxonomy
from reject_root import classify, load_reject_root
from tree import Dataset

LENGTH = 150
# Library strategies that sequence the genome as it is. Bisulfite conversion
# rewrites the bases, and ChIP and FAIRE libraries of infected cell lines are
# host chromatin, so runs of those kinds are left out.
STRATEGIES = {"WGS", "RNA-Seq", "AMPLICON", "Targeted-Capture", "OTHER"}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--runs_csv", default="data/manifests/sra_runs.csv")
    parser.add_argument("--sra_dir", default="data/sra")
    parser.add_argument("--encoded_dir", default="data/encoded")
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--kraken_db", default=None)
    parser.add_argument("--taxonomy", default="data/kraken2/taxonomy")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--confidence", type=float, default=0.9)
    parser.add_argument("--out", default="results/real_reads.json")
    args = parser.parse_args()
    device = torch.device("cuda")

    with open(args.runs_csv) as handle:
        listed = list(csv.DictReader(handle))
    runs, skipped = [], []
    for r in listed:
        present = os.path.exists(os.path.join(args.sra_dir, r["run"] + "_2.fastq"))
        (runs if r["strategy"] in STRATEGIES and present else skipped).append(r)
    print(f"{len(runs)} runs used, {len(skipped)} left out "
          f"({collections.Counter(r['strategy'] for r in skipped).most_common()})", flush=True)

    # ---- crop and encode ----
    packed, fasta_dir = [], os.path.join(args.sra_dir, "cropped")
    os.makedirs(fasta_dir, exist_ok=True)
    for r in runs:
        raw = read_fastq(os.path.join(args.sra_dir, r["run"] + "_1.fastq")) + \
            read_fastq(os.path.join(args.sra_dir, r["run"] + "_2.fastq"))
        reads = [s[:LENGTH] for s in raw if len(s) >= LENGTH]
        r["reads_raw"], r["reads_used"] = len(raw), len(reads)
        packed.append(encode_sequences(reads))
        with open(os.path.join(fasta_dir, r["run"] + ".fa"), "w") as out:
            out.write("".join(f">{i}\n{s}\n" for i, s in enumerate(reads)))
    runs = [r for r in runs if r["reads_used"] >= 1000]
    packed = [p for p in packed if len(p) >= 1000]

    with open(args.genome_manifest) as handle:
        species_taxid = {g["species"]: int(g["species_tax_id"]) for g in csv.DictReader(handle)}

    # ---- Kraken2 on the same reads ----
    viral = [None] * len(runs)                                  # per run: reads Kraken2 gives to the true species
    kraken = [dict() for _ in runs]
    if args.kraken_db:
        parent, rank = load_taxonomy(args.taxonomy)
        species_of = {}
        for i, r in enumerate(runs):
            assigned = os.path.join(fasta_dir, r["run"] + ".k2")
            subprocess.run(["kraken2", "--db", args.kraken_db, "--threads", str(args.threads), "--output", assigned,
                            os.path.join(fasta_dir, r["run"] + ".fa")], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            truth = species_taxid[r["species"]]
            hit = np.zeros(r["reads_used"], dtype=bool)
            votes, classified = collections.Counter(), 0
            with open(assigned) as handle:
                for line in handle:
                    status, name, taxid = line.split("\t")[:3]
                    if status != "C":
                        continue
                    classified += 1
                    taxid = int(taxid)
                    if taxid not in species_of:
                        species_of[taxid] = next((t for t in lineage(taxid, parent) if rank.get(t) == "species"), None)
                    if species_of[taxid] is not None:
                        votes[species_of[taxid]] += 1
                        hit[int(name)] = species_of[taxid] == truth
            viral[i] = hit
            kraken[i] = {"classified": classified / r["reads_used"], "true_species_share": float(hit.mean()),
                         "call_correct": bool(votes) and votes.most_common(1)[0][0] == truth}

    # ---- the trees ----
    result = {"runs": [{k: r[k] for k in ("run", "species", "family", "strategy", "source", "model",
                                           "reads_raw", "reads_used")} | {"kraken2": kraken[i]}
                       for i, r in enumerate(runs)],
              "left_out": [{"run": r["run"], "strategy": r["strategy"]} for r in skipped],
              "confidence": args.confidence, "trees": []}
    data = None
    for path in args.checkpoints:
        train_args = torch.load(path, map_location="cpu", weights_only=False)["args"]
        if data is None:
            data = Dataset(args.encoded_dir, args.genome_manifest, train_args["levels"], device)
            shifts = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)
            species_index = {name: i for i, name in enumerate(data.names["species"])}
            family_index = {name: i for i, name in enumerate(data.names["family"])}
        models, _ = load_tree(path, data, device)
        reject_root = load_reject_root(path, device)
        n_species = len(data.names["species"])
        share_all = np.zeros((len(runs), n_species))
        per_run = []
        with torch.no_grad():
            for i, r in enumerate(runs):
                bits = (torch.from_numpy(packed[i]).to(device).unsqueeze(-1) >> shifts) & 1
                x = bits.reshape(len(packed[i]), -1).float() * 2 - 1
                species, family, prob = (t.cpu().numpy() for t in classify(models, data, x)[:3])
                truth, truth_family = species_index[r["species"]], family_index[r["family"]]
                counts = np.bincount(species, minlength=n_species)
                share_all[i] = counts / counts.sum()
                sure = prob >= args.confidence
                sure_counts = np.bincount(species[sure], minlength=n_species)
                row = {"run": r["run"],
                       "all": {"call_correct": bool(counts.argmax() == truth),
                               "true_species_share": float((species == truth).mean()),
                               "true_family_share": float((family == truth_family).mean()),
                               "rank_of_true_species": int((counts > counts[truth]).sum()) + 1},
                       "confident": {"kept": float(sure.mean()),
                                     "call_correct": bool(sure.any() and sure_counts.argmax() == truth),
                                     "true_species_share": float((species[sure] == truth).mean()) if sure.any() else None}}
                if reject_root is not None:
                    kept_species, _, _, rejected = (t.cpu().numpy() for t in classify(models, data, x, reject_root))
                    kept = ~rejected
                    kept_counts = np.bincount(kept_species[kept], minlength=n_species)
                    row["reject_root"] = {
                        "kept": float(kept.mean()),
                        "call_correct": bool(kept.any() and kept_counts.argmax() == truth),
                        "true_species_share": float((kept_species[kept] == truth).mean()) if kept.any() else None,
                        "rank_of_true_species": int((kept_counts > kept_counts[truth]).sum()) + 1}
                    if viral[i] is not None and viral[i].sum() >= 50:
                        row["reject_root"]["viral_reads_rejected"] = float(rejected[viral[i]].mean())
                        row["reject_root"]["other_reads_rejected"] = float(rejected[~viral[i]].mean()) \
                            if (~viral[i]).any() else None
                if viral[i] is not None and viral[i].sum() >= 50:
                    row["viral_reads"] = {"reads": int(viral[i].sum()),
                                          "species_accuracy": float((species[viral[i]] == truth).mean()),
                                          "family_accuracy": float((family[viral[i]] == truth_family).mean()),
                                          "median_path_probability": float(np.median(prob[viral[i]]))}
                    row["other_reads"] = {"median_path_probability": float(np.median(prob[~viral[i]]))
                                          if (~viral[i]).any() else None}
                per_run.append(row)
        # Enrichment: a run's vote shares against the median shares of the other runs.
        for i, r in enumerate(runs):
            others = np.median(np.delete(share_all, i, axis=0), axis=0)
            ratio = (share_all[i] + 1e-4) / (others + 1e-4)
            truth = species_index[r["species"]]
            per_run[i]["enrichment"] = {"call_correct": bool(ratio.argmax() == truth),
                                        "rank_of_true_species": int((ratio > ratio[truth]).sum()) + 1}
        with_viral = [row["viral_reads"] for row in per_run if "viral_reads" in row]
        summary = {
            "checkpoint": path, "bits": train_args["bits"], "hidden": train_args["hidden"], "runs": len(runs),
            "call_correct_all": float(np.mean([row["all"]["call_correct"] for row in per_run])),
            "call_correct_confident": float(np.mean([row["confident"]["call_correct"] for row in per_run])),
            "call_correct_enrichment": float(np.mean([row["enrichment"]["call_correct"] for row in per_run])),
            "call_correct_reject_root": float(np.mean([row["reject_root"]["call_correct"] for row in per_run]))
            if reject_root is not None else None,
            "detectable": {key: float(np.mean([row[key]["call_correct"] for row in per_run if "viral_reads" in row]))
                           for key in ("all", "confident", "enrichment") + (("reject_root",) if reject_root is not None else ())},
            "runs_with_viral_reads": len(with_viral),
            "viral_species_accuracy": float(np.mean([v["species_accuracy"] for v in with_viral])) if with_viral else None,
            "viral_family_accuracy": float(np.mean([v["family_accuracy"] for v in with_viral])) if with_viral else None,
        }
        print(json.dumps(summary), flush=True)
        result["trees"].append({"summary": summary, "per_run": per_run})
    if args.kraken_db:
        result["kraken2_call_correct"] = float(np.mean([k["call_correct"] for k in kraken]))
        result["kraken2_call_correct_detectable"] = float(np.mean(
            [k["call_correct"] for k, hit in zip(kraken, viral) if hit.sum() >= 50]))
        result["kraken2_median_true_species_share"] = float(np.median([k["true_species_share"] for k in kraken]))
        print(f"Kraken2: correct call on {result['kraken2_call_correct']:.3f} of runs, "
              f"median share of reads to the true species {result['kraken2_median_true_species_share']:.3f}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(result, handle, indent=1)


if __name__ == "__main__":
    main()
