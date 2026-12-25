#!/usr/bin/env python3
"""
Accuracy by the containment of the test genome (limitations, Section 10 of the paper).

The folds separate genomes, not lineages (src/containment.py). This script splits the test reads of a tree by the
containment of their genome (strata between the thresholds given) and reports, for each stratum, the share of reads
that hard gating classifies correctly and the share of specimens that the vote of their reads classifies correctly.
Where the per-read records of the validation fold exist (results/eval_<tag>_val/), it also applies the forwarding rule
of the edge node (vote margin at or below a quantile of the validation margins, as in src/thresholds_on_validation.py)
and reports the share of specimens forwarded and the accuracy of the specimens kept, per stratum. With --kraken_folds,
the per-read output of Kraken2 (src/kraken2_baseline.py) is split in the same way: reads correct with unassigned reads
counted as errors, specimens by the vote of the reads assigned at species level.

The containment of a genome is taken against all four other folds: the three training folds and the validation fold
of the tree, which are also the four folds of the Kraken2 database.

    python src/containment_accuracy.py results/eval_h128x64/b4_f3_s0.npz results/eval_h128x64/b4_f4_s0.npz \
        --out results/containment_accuracy.csv
    python src/containment_accuracy.py results/eval_h64x32/b4_f?_s0.npz --thresholds 0.5,0.99 --kraken_folds 0,1,2,3,4 \
        --out results/containment_accuracy_main.csv

Needs the per-read records written by src/evaluate_tree.py, results/containment.csv, and data/encoded/index.csv; no GPU.
For the 4-bit 128x64 tree on folds 3 and 4, it gives 43.3% and 45.7% of the reads at containment below 0.5 against
85.9% and 85.3% for the other genomes, and 95.8% and 98.1% of the specimens against 100.0% and 99.7%.
"""

import argparse
import collections
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def strata(thresholds):
    """(name, low, high) for the intervals between the thresholds; the last one is closed above."""
    edges = [0.0] + list(thresholds) + [float("inf")]
    out = []
    for low, high in zip(edges[:-1], edges[1:]):
        if low == 0.0:
            name = f"below {high:g}"
        elif high == float("inf"):
            name = f"{low:g} and above"
        else:
            name = f"{low:g} to below {high:g}"
        out.append((name, low, high))
    return out


def votes_of(record):
    """Per specimen: its id, whether the vote is right, and the vote margin (share of the winner minus the runner-up)."""
    truth, hard = record["truth"][:, 2].astype(np.int64), record["hard"][:, 2].astype(np.int64)
    ids, inverse = np.unique(record["specimen"], return_inverse=True)
    votes = np.zeros((len(ids), int(max(truth.max(), hard.max())) + 1), np.int64)
    np.add.at(votes, (inverse, hard), 1)
    label = np.zeros(len(ids), np.int64)
    label[inverse] = truth
    ordered = np.sort(votes, axis=1)
    margin = (ordered[:, -1] - ordered[:, -2]) / votes.sum(1)
    return ids, votes.argmax(1) == label, margin


def kraken_fold(fold, args, contain):
    """Reads and specimens correct for the Kraken2 output of one fold, per specimen."""
    with open(args.genome_manifest) as handle:
        species_taxid = {g["species"]: int(g["species_tax_id"]) for g in csv.DictReader(handle)}
    parent, rank = {}, {}
    with open(os.path.join(args.taxonomy, "nodes.dmp")) as handle:
        for line in handle:
            parts = line.split("\t|\t")
            parent[int(parts[0])], rank[int(parts[0])] = int(parts[1]), parts[2]
    species_of = {}

    def species_level(taxid):
        if taxid not in species_of:
            node, seen, found = taxid, set(), None
            while node in parent and node not in seen:
                if rank.get(node) == "species":
                    found = node
                    break
                seen.add(node)
                node = parent[node]
            species_of[taxid] = found
        return species_of[taxid]

    with open(args.specimen_manifest) as handle:
        specimens = [s for s in csv.DictReader(handle) if int(s["fold"]) == fold]
    reads = np.zeros(len(specimens), np.int64)
    right = np.zeros(len(specimens), np.int64)
    votes = [collections.Counter() for _ in specimens]
    with open(os.path.join(args.kraken_dir, f"assigned_fold{fold}.tsv")) as handle:
        for line in handle:
            status, name, taxid = line.split("\t")[:3]
            index = int(name[1:name.index("_")])
            reads[index] += 1
            if status != "C":
                continue
            level = species_level(int(taxid))
            if level is not None:
                votes[index][level] += 1
                right[index] += level == species_taxid[specimens[index]["species"]]
    specimen_right = np.array([bool(v) and v.most_common(1)[0][0] == species_taxid[s["species"]]
                               for v, s in zip(votes, specimens)])
    return np.array([contain[s["accession"]] for s in specimens]), reads, right, specimen_right


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="*", help="per-read records of src/evaluate_tree.py (.npz)")
    parser.add_argument("--containment", default=os.path.join(HERE, "..", "results", "containment.csv"))
    parser.add_argument("--index", default=os.path.join(HERE, "..", "data", "encoded", "index.csv"))
    parser.add_argument("--threshold", type=float, default=0.5, help="one threshold, two strata (as in the first version)")
    parser.add_argument("--thresholds", default=None, help="comma-separated thresholds, e.g. 0.5,0.99 for three strata")
    parser.add_argument("--forward_quantile", type=float, default=0.05,
                        help="forwarding: quantile of the validation vote margins used as the threshold")
    parser.add_argument("--kraken_folds", default="", help="folds whose Kraken2 output is split in the same way")
    parser.add_argument("--kraken_dir", default="data/kraken2")
    parser.add_argument("--taxonomy", default="data/kraken2/taxonomy")
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--specimen_manifest", default="data/manifests/specimen_manifest.csv")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    thresholds = [float(t) for t in args.thresholds.split(",")] if args.thresholds else [args.threshold]

    with open(args.containment, newline="") as handle:
        contain = {row["accession"]: float(row["containment"]) for row in csv.DictReader(handle)}
    with open(args.index, newline="") as handle:
        of_specimen = np.array([contain[row["accession"]] for row in csv.DictReader(handle)])

    rows = []
    for path in args.files:
        record = np.load(path)
        meta = json.loads(str(record["meta"]))
        specimen = record["specimen"]
        read_right = record["hard"][:, 2] == record["truth"][:, 2]
        ids, specimen_right, margin = votes_of(record)
        folder, name = os.path.split(path)
        val_path = os.path.join(folder.rstrip("/") + "_val", name)
        sent = None
        if os.path.exists(val_path):
            _, _, val_margin = votes_of(np.load(val_path))
            sent = margin <= np.quantile(val_margin, args.forward_quantile)
        for label, low, high in strata(thresholds):
            reads = (of_specimen[specimen] >= low) & (of_specimen[specimen] < high)
            specimens = (of_specimen[ids] >= low) & (of_specimen[ids] < high)
            row = {"run": os.path.basename(os.path.dirname(path)) + "/" + name[:-4], "bits": meta["bits"],
                   "fold": meta["fold"], "containment": label, "specimens": int(specimens.sum()),
                   "reads": int(reads.sum()), "reads_correct": round(float(read_right[reads].mean()), 4),
                   "specimens_correct": round(float(specimen_right[specimens].mean()), 4),
                   "specimens_wrong": int((~specimen_right[specimens]).sum()), "forwarded": "", "kept_correct": "",
                   "wrong_kept": ""}
            if sent is not None:
                kept = specimens & ~sent
                row["forwarded"] = round(float(sent[specimens].mean()), 4)
                row["kept_correct"] = round(float(specimen_right[kept].mean()), 4)
                row["wrong_kept"] = int((~specimen_right[kept]).sum())
            rows.append(row)
            print(row)

    for fold in (int(f) for f in args.kraken_folds.split(",") if f != ""):
        value, reads, right, specimen_right = kraken_fold(fold, args, contain)
        for label, low, high in strata(thresholds):
            part = (value >= low) & (value < high)
            row = {"run": f"kraken2/fold{fold}", "bits": "", "fold": fold, "containment": label,
                   "specimens": int(part.sum()), "reads": int(reads[part].sum()),
                   "reads_correct": round(float(right[part].sum() / reads[part].sum()), 4),
                   "specimens_correct": round(float(specimen_right[part].mean()), 4),
                   "specimens_wrong": int((~specimen_right[part]).sum()), "forwarded": "", "kept_correct": "",
                   "wrong_kept": ""}
            rows.append(row)
            print(row)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
