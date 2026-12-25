#!/usr/bin/env python3
"""
Accuracy by containment stratum, split by how close a genome of another species is.

src/containment_accuracy.py splits the test genomes by their containment in the closest same-species genome of the
other folds. src/containment_any_species.py adds, for each genome, the largest containment in a genome of another
species. This script writes one row per test specimen and model:

  stratum            of the same-species containment (--thresholds, as in src/containment_accuracy.py)
  other_containment  largest share of the genome's 21-mers in one genome of another species of the other folds
  reads, reads_correct, voted_species, vote_correct
  wrong_species, wrong_reads   the wrong species that receives the most reads, and how many

and, in --confusion_out, the wrong reads of each stratum by true and predicted species (pairs of species with at
least --confusion_min_reads reads; the total of the wrong reads of a stratum is reads minus reads_correct). With
--kraken_folds the per-read output of Kraken2 is added in the same form (reads not assigned at species level count as
wrong and do not vote).

    python src/containment_closest_accuracy.py results/eval_h64x32/b4_f?_s0.npz results/eval_h64x32/b32_f?_s0.npz \
        --kraken_folds 0,1,2,3,4 --specimens_out results/containment_closest_specimens.csv \
        --confusion_out results/containment_closest_confusion.csv --out results/containment_closest_accuracy.csv

--out holds the summary per model and stratum, for all specimens and split at --other_threshold (default 0.5: a genome
of another species holds at least half of the 21-mers): specimens, reads correct and specimens correct, as the mean
over the folds (as in Table S20) and pooled. Needs the per-read records of src/evaluate_tree.py; no GPU.
"""

import argparse
import collections
import csv
import json
import os

import numpy as np

from containment_accuracy import strata


def tree_rows(path, info, of_index):
    record = np.load(path)
    meta, names = json.loads(str(record["meta"])), json.loads(str(record["names"]))["species"]
    truth, hard = record["truth"][:, 2].astype(np.int64), record["hard"][:, 2].astype(np.int64)
    ids, inverse = np.unique(record["specimen"], return_inverse=True)
    votes = np.zeros((len(ids), len(names)), np.int64)
    np.add.at(votes, (inverse, hard), 1)
    label = np.zeros(len(ids), np.int64)
    label[inverse] = truth
    run = os.path.basename(os.path.dirname(path)) + "/" + os.path.basename(path)[:-4]
    rows = []
    for k, specimen in enumerate(ids):
        accession = of_index[int(specimen)]
        assert info[accession]["species"] == names[label[k]], "records and manifest disagree on the species"
        wrong = votes[k].copy()
        wrong[label[k]] = 0
        rows.append({"run": run, "bits": meta["bits"], "fold": meta["fold"], "specimen": int(specimen),
                     "accession": accession, "species": names[label[k]], "reads": int(votes[k].sum()),
                     "reads_correct": int(votes[k, label[k]]), "voted_species": names[int(votes[k].argmax())],
                     "vote_correct": int(votes[k].argmax() == label[k]),
                     "wrong_species": names[int(wrong.argmax())] if wrong.any() else "",
                     "wrong_reads": int(wrong.max())})
    return rows


def kraken_rows(fold, args, info):
    with open(args.genome_manifest) as handle:
        name_of = {int(g["species_tax_id"]): g["species"] for g in csv.DictReader(handle)}
    taxid_of = {name: taxid for taxid, name in name_of.items()}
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
    votes = [collections.Counter() for _ in specimens]
    with open(os.path.join(args.kraken_dir, f"assigned_fold{fold}.tsv")) as handle:
        for line in handle:
            status, name, taxid = line.split("\t")[:3]
            index = int(name[1:name.index("_")])
            reads[index] += 1
            if status == "C":
                level = species_level(int(taxid))
                if level is not None:
                    votes[index][level] += 1
    rows = []
    for k, s in enumerate(specimens):
        truth = taxid_of[s["species"]]
        ranked = votes[k].most_common()
        wrong = [(t, n) for t, n in ranked if t != truth]
        rows.append({"run": f"kraken2/fold{fold}", "bits": "", "fold": fold, "specimen": k,
                     "accession": s["accession"], "species": s["species"], "reads": int(reads[k]),
                     "reads_correct": votes[k][truth],
                     "voted_species": name_of.get(ranked[0][0], str(ranked[0][0])) if ranked else "",
                     "vote_correct": int(bool(ranked) and ranked[0][0] == truth),
                     "wrong_species": name_of.get(wrong[0][0], str(wrong[0][0])) if wrong else "",
                     "wrong_reads": wrong[0][1] if wrong else 0})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="*", help="per-read records of src/evaluate_tree.py (.npz)")
    parser.add_argument("--closest", default="results/containment_any_species.csv")
    parser.add_argument("--index", default="data/encoded/index.csv")
    parser.add_argument("--thresholds", default="0.5,0.99")
    parser.add_argument("--other_threshold", type=float, default=0.5)
    parser.add_argument("--kraken_folds", default="")
    parser.add_argument("--kraken_dir", default="data/kraken2")
    parser.add_argument("--taxonomy", default="data/kraken2/taxonomy")
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--specimen_manifest", default="data/manifests/specimen_manifest.csv")
    parser.add_argument("--specimens_out", required=True)
    parser.add_argument("--confusion_out", default=None)
    parser.add_argument("--confusion_min_reads", type=int, default=1000)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    levels = strata([float(t) for t in args.thresholds.split(",")])

    with open(args.closest, newline="") as handle:
        info = {row["accession"]: row for row in csv.DictReader(handle)}
    with open(args.index, newline="") as handle:
        of_index = [row["accession"] for row in csv.DictReader(handle)]

    def stratum(accession):
        value = float(info[accession]["same_containment"] or 0.0)
        return next(name for name, low, high in levels if low <= value < high)

    rows, confusion = [], collections.Counter()
    for path in args.files:
        part = tree_rows(path, info, of_index)
        rows += part
        if args.confusion_out:
            record = np.load(path)
            names = json.loads(str(record["names"]))["species"]
            truth, hard = record["truth"][:, 2].astype(np.int64), record["hard"][:, 2].astype(np.int64)
            level_of = np.array([[n for n, _, _ in levels].index(stratum(a)) for a in of_index])[record["specimen"]]
            close = np.array([float(info[a]["other_containment"]) >= args.other_threshold
                              for a in of_index])[record["specimen"]]
            wrong = truth != hard
            key = ((level_of[wrong] * 2 + close[wrong]) * len(names) + truth[wrong]) * len(names) + hard[wrong]
            values, counts = np.unique(key, return_counts=True)
            bits = part[0]["bits"]
            for value, count in zip(values, counts):
                rest, predicted = divmod(int(value), len(names))
                rest, true = divmod(rest, len(names))
                level, near = divmod(rest, 2)
                confusion[(bits, levels[level][0], near, names[true], names[predicted])] += int(count)
        print("read", path, flush=True)
    for fold in (int(f) for f in args.kraken_folds.split(",") if f != ""):
        rows += kraken_rows(fold, args, info)
        print("read Kraken2 fold", fold, flush=True)

    for row in rows:
        extra = info[row["accession"]]
        row["stratum"] = stratum(row["accession"])
        for key in ("same_containment", "other_containment", "other_species", "closest"):
            row[key] = extra[key]
    os.makedirs(os.path.dirname(os.path.abspath(args.specimens_out)), exist_ok=True)
    with open(args.specimens_out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if args.confusion_out:
        with open(args.confusion_out, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["bits", "stratum", f"other_species_at_least_{args.other_threshold:g}", "species",
                             "predicted_species", "reads"])
            for key, count in sorted(confusion.items(), key=lambda item: (item[0][:3], -item[1])):
                if count >= args.confusion_min_reads:
                    writer.writerow(list(key) + [count])

    # Summary: per model (run without the fold), stratum and group.
    summary = []
    models = sorted({(row["run"].split("/")[0], str(row["bits"])) for row in rows})
    groups = (("all", lambda r: True),
              (f"other species below {args.other_threshold:g}",
               lambda r: float(r["other_containment"]) < args.other_threshold),
              (f"other species at least {args.other_threshold:g}",
               lambda r: float(r["other_containment"]) >= args.other_threshold),
              ("closest genome of the same species", lambda r: r["closest"] == "same"),
              ("closest genome of another species or tie", lambda r: r["closest"] != "same"))
    for model, bits in models:
        mine = [r for r in rows if r["run"].split("/")[0] == model and str(r["bits"]) == bits]
        for name, _, _ in levels:
            for group, test in groups:
                part = [r for r in mine if r["stratum"] == name and test(r)]
                if not part:
                    summary.append({"model": model, "bits": bits, "stratum": name, "group": group, "genomes": 0,
                                    "specimens": 0})
                    continue
                per_fold_reads, per_fold_specimens = [], []
                for fold in sorted({r["fold"] for r in part}):
                    f = [r for r in part if r["fold"] == fold]
                    per_fold_reads.append(sum(r["reads_correct"] for r in f) / sum(r["reads"] for r in f))
                    per_fold_specimens.append(np.mean([r["vote_correct"] for r in f]))
                summary.append({
                    "model": model, "bits": bits, "stratum": name, "group": group,
                    "genomes": len({r["accession"] for r in part}), "specimens": len(part),
                    "species": len({r["species"] for r in part}),
                    "reads": sum(r["reads"] for r in part),
                    "reads_correct_pooled": round(sum(r["reads_correct"] for r in part) / sum(r["reads"] for r in part), 4),
                    "reads_correct_fold_mean": round(float(np.mean(per_fold_reads)), 4),
                    "specimens_correct_pooled": round(float(np.mean([r["vote_correct"] for r in part])), 4),
                    "specimens_correct_fold_mean": round(float(np.mean(per_fold_specimens)), 4),
                    "specimens_wrong": sum(1 - r["vote_correct"] for r in part),
                    "folds": len(per_fold_reads)})
    fields = ["model", "bits", "stratum", "group", "genomes", "specimens", "species", "reads", "reads_correct_pooled",
              "reads_correct_fold_mean", "specimens_correct_pooled", "specimens_correct_fold_mean", "specimens_wrong",
              "folds"]
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
