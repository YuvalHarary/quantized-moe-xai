#!/usr/bin/env python3
"""
Shapley attribution on sequenced reads of public runs.

Every other attribution of this work explains simulated reads. This script
explains reads of the public sequencing runs of src/real_reads.py, so that the
agreement between networks can be measured where the reads carry the errors of
a real instrument.

A sequenced read has no label of its own; only the run has one. The reads
explained are therefore reads that Kraken2 assigns to the labelled species of
their run (the files written by src/real_reads.py next to the cropped reads),
and the output explained is the log-probability of that species along its
path, as in src/explain.py. Runs with fewer than 50 such reads are left out,
as everywhere else. The same reads are chosen for every checkpoint.

The output has the layout of src/explain.py, so src/agreement_pairs.py
compares the networks.

    python src/real_explain.py --checkpoint checkpoints/a.pt --out results/attribution_real/a.npz
"""

import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from encode_reads import encode_sequences
from explain import PathScorer, faithfulness_curves, load_tree, shapley_read
from kraken2_baseline import lineage, load_taxonomy
from tree import Dataset


def confirmed_reads(run, truth, fasta_dir, parent, rank, species_of):
    """Sequences of the reads of a run that Kraken2 assigns to the species `truth`, with their numbers."""
    hits = []
    with open(os.path.join(fasta_dir, run + ".k2")) as handle:
        for line in handle:
            status, name, taxid = line.split("\t")[:3]
            if status != "C":
                continue
            taxid = int(taxid)
            if taxid not in species_of:
                species_of[taxid] = next((t for t in lineage(taxid, parent) if rank.get(t) == "species"), None)
            if species_of[taxid] == truth:
                hits.append(int(name))
    wanted, sequences = set(hits), {}
    with open(os.path.join(fasta_dir, run + ".fa")) as handle:
        for header in handle:
            sequence = next(handle).strip()
            number = int(header[1:])
            if number in wanted:
                sequences[number] = sequence
    return sorted(sequences), sequences


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--runs_csv", default="data/manifests/sra_runs.csv")
    parser.add_argument("--sra_dir", default="data/sra")
    parser.add_argument("--encoded_dir", default="data/encoded")
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--taxonomy", default="data/kraken2/taxonomy")
    parser.add_argument("--reads_per_run", type=int, default=16)
    parser.add_argument("--permutations", type=int, default=512)
    parser.add_argument("--read_seed", type=int, default=0)
    parser.add_argument("--perm_seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    device = torch.device("cuda")
    train_args = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["args"]
    data = Dataset(args.encoded_dir, args.genome_manifest, train_args["levels"], device)
    models, _ = load_tree(args.checkpoint, data, device)
    species_index = {name: i for i, name in enumerate(data.names["species"])}
    with open(args.genome_manifest) as handle:
        species_taxid = {g["species"]: int(g["species_tax_id"]) for g in csv.DictReader(handle)}
    parent, rank = load_taxonomy(args.taxonomy)
    fasta_dir = os.path.join(args.sra_dir, "cropped")

    # The reads: the same for every checkpoint, chosen from the read seed and the run only.
    with open(args.runs_csv) as handle:
        listed = sorted(csv.DictReader(handle), key=lambda r: r["run"])
    species_of, run_names, numbers, sequences, labels = {}, [], [], [], []
    for position, r in enumerate(listed):
        if not os.path.exists(os.path.join(fasta_dir, r["run"] + ".k2")) or r["species"] not in species_index:
            continue
        found, by_number = confirmed_reads(r["run"], species_taxid[r["species"]], fasta_dir, parent, rank, species_of)
        if len(found) < 50:
            continue
        chooser = np.random.default_rng(1000 * args.read_seed + position)
        species = species_index[r["species"]]
        family = int(data.parent[2][species])
        for number in sorted(chooser.choice(found, size=min(args.reads_per_run, len(found)), replace=False).tolist()):
            run_names.append(r["run"])
            numbers.append(number)
            sequences.append(by_number[number])
            labels.append([int(data.parent[1][family]), family, species])
    labels = torch.tensor(labels, device=device)
    shifts = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)
    packed = torch.from_numpy(encode_sequences(sequences)).to(device)
    reads = ((packed.unsqueeze(-1) >> shifts) & 1).reshape(len(sequences), -1).float() * 2 - 1

    generator = torch.Generator(device=device).manual_seed(args.perm_seed)
    curve_generator = torch.Generator(device=device).manual_seed(args.read_seed)
    phi_all = np.zeros((len(reads), 1024, len(data.levels)), dtype=np.float32)
    f_full_all = np.zeros((len(reads), len(data.levels)), dtype=np.float32)
    f_empty_all = np.zeros_like(f_full_all)
    curves_all = np.zeros((len(reads), 3, 2, 21), dtype=np.float32)
    started = time.time()
    for row, x in enumerate(reads):
        present = torch.nonzero(x > 0).flatten()
        scorer = PathScorer(data, models, labels[row])
        phi, f_full, f_empty = shapley_read(scorer, present, args.permutations, generator)
        phi_all[row, present.cpu().numpy()] = phi.cpu().numpy()
        f_full_all[row], f_empty_all[row] = f_full.cpu().numpy(), f_empty.cpu().numpy()
        curves_all[row] = faithfulness_curves(scorer, present, phi.sum(1), curve_generator).cpu().numpy()
    seconds = time.time() - started

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(
        args.out, phi=phi_all, f_full=f_full_all, f_empty=f_empty_all, curves=curves_all,
        read_index=np.arange(len(reads)), labels=labels.cpu().numpy(),
        run=np.array(run_names), read_in_run=np.array(numbers),
        meta=json.dumps({"checkpoint": args.checkpoint, "levels": data.levels, "bits": train_args["bits"],
                         "fold": train_args["fold"], "seed": train_args["seed"],
                         "permutations": args.permutations, "read_seed": args.read_seed,
                         "perm_seed": args.perm_seed, "reads": len(reads), "runs": len(set(run_names)),
                         "seconds": seconds, "target": "labelled species of the run"}))
    print(f"explained {len(reads)} sequenced reads of {len(set(run_names))} runs in {seconds:.0f} s")


if __name__ == "__main__":
    main()
