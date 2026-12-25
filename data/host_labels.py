#!/usr/bin/env python3
"""
Host class of every genome, from the host recorded with it at NCBI.

The host field is free text (a species, a genus, a family, sometimes with a
qualifier). It is resolved against the NCBI taxonomy by name, falling back to
its first two words and then its first word, and the host is placed in one of
four classes by its lineage:

  human          Homo sapiens
  mammal         any other mammal
  bird           Aves
  other          arthropods, fishes and every other host

Genomes without a host, or with a host the taxonomy does not know, get no
class and are left out of the host task.

Folds for the host task are by species: all genomes of a species share a fold,
so the host of a test genome is predicted from other species.

    python data/host_labels.py        -> data/manifests/host_labels.csv
"""

import argparse
import collections
import csv
import os
import sys

HUMAN, MAMMALS, BIRDS = 9606, 40674, 8782


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--taxonomy", default="data/kraken2/taxonomy")
    parser.add_argument("--out", default="data/manifests/host_labels.csv")
    args = parser.parse_args()

    with open(args.genome_manifest) as handle:
        genomes = list(csv.DictReader(handle))
    wanted = set()
    for g in genomes:
        words = g["host"].lower().split()
        wanted.update({" ".join(words), " ".join(words[:2]), " ".join(words[:1])})
    wanted.discard("")

    taxid_of = {}
    with open(os.path.join(args.taxonomy, "names.dmp")) as handle:
        for line in handle:
            parts = line.split("\t|\t")
            name = parts[1].lower()
            if name in wanted and (name not in taxid_of or parts[3].startswith("scientific name")):
                taxid_of[name] = int(parts[0])
    parent = {}
    with open(os.path.join(args.taxonomy, "nodes.dmp")) as handle:
        for line in handle:
            parts = line.split("\t|\t", 2)
            parent[int(parts[0])] = int(parts[1])

    def host_class(host):
        words = host.lower().split()
        taxid = next((taxid_of[name] for name in (" ".join(words), " ".join(words[:2]), " ".join(words[:1]))
                      if name in taxid_of), None)
        if taxid is None:
            return None, ""
        node, seen = taxid, set()
        while node not in seen:
            seen.add(node)
            if node == HUMAN:
                return taxid, "human"
            if node == MAMMALS:
                return taxid, "mammal"
            if node == BIRDS:
                return taxid, "bird"
            node = parent.get(node, node)
        return taxid, "other"

    # Species-level folds: species in order of name, dealt in rotation within each family.
    fold_of = {}
    per_family = collections.Counter()
    for family, species in sorted({(g["family"], g["species"]) for g in genomes}):
        fold_of[species] = per_family[family] % 5
        per_family[family] += 1

    rows, counts = [], collections.Counter()
    for g in genomes:
        taxid, cls = host_class(g["host"]) if g["host"] else (None, "")
        counts[cls or "none"] += 1
        rows.append({"accession": g["accession"], "species": g["species"], "family": g["family"],
                     "host": g["host"], "host_tax_id": taxid or "", "host_class": cls,
                     "species_fold": fold_of[g["species"]]})
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(dict(counts))
    by_species = collections.defaultdict(collections.Counter)
    for r in rows:
        if r["host_class"]:
            by_species[r["species"]][r["host_class"]] += 1
    print("species by majority host class:",
          dict(collections.Counter(c.most_common(1)[0][0] for c in by_species.values())))
    print("species with more than one host class:", sum(len(c) > 1 for c in by_species.values()))
    unresolved = collections.Counter(g["host"] for g, r in zip(genomes, rows) if g["host"] and not r["host_class"])
    print("unresolved hosts:", unresolved.most_common(15))


if __name__ == "__main__":
    sys.exit(main())
