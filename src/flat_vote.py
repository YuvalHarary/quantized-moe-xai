#!/usr/bin/env python3
"""
Specimen accuracy of single (flat) networks against the number of reads per specimen.

src/reads_per_specimen.py does this for the trees from their per-read records.
A single network over the species has no such record, so this script classifies
the test reads of a checkpoint (src/train_tree.py --levels species) and, for
each number of reads n, takes n reads of every test specimen at random without
replacement and calls the specimen by their majority vote. The draw is the same
as in src/reads_per_specimen.py.

    python src/flat_vote.py checkpoints/flat/species_b4_f0_s0_flat1744x128.pt --out results/flat_vote.csv
"""

import argparse
import csv
import json
import os

import numpy as np
import torch

from explain import load_tree
from tree import Dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--encoded_dir", default="data/encoded")
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--reads", type=int, nargs="+", default=[1, 3, 10, 30, 100, 300, 1000, 4000])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    device = torch.device("cuda")
    rows = []
    for path in args.checkpoints:
        train_args = torch.load(path, map_location="cpu", weights_only=False)["args"]
        data = Dataset(args.encoded_dir, args.genome_manifest, train_args["levels"], device)
        assert len(data.levels) == 1, "a flat network has one level"
        models, _ = load_tree(path, data, device)
        model = next(m for m in models.values() if m is not None)
        test = torch.nonzero(data.fold == train_args["fold"]).flatten()
        pred = []
        with torch.no_grad():
            for start in range(0, len(test), 16384):
                pred.append(model.exact_logits(data.unpack(test[start:start + 16384])).argmax(1).cpu())
        pred = torch.cat(pred).numpy().astype(np.int64)
        truth = data.labels[test][:, 0].cpu().numpy().astype(np.int64)
        specimen = data.read_specimen[test].cpu().numpy()
        rng = np.random.default_rng(args.seed)
        order = np.lexsort((rng.random(len(specimen)), specimen))
        ids, first, counts = np.unique(specimen[order], return_index=True, return_counts=True)
        classes = int(max(pred.max(), truth.max())) + 1
        name = os.path.basename(path)[:-3]
        for n in args.reads:
            right = 0
            for start, count in zip(first, counts):
                take = order[start:start + min(n, count)]
                right += np.bincount(pred[take], minlength=classes).argmax() == truth[take[0]]
            rows.append({"checkpoint": name, "bits": train_args["bits"], "fold": train_args["fold"], "seed": train_args["seed"],
                         "steps": train_args["steps"], "hidden": "x".join(map(str, train_args["hidden"])), "reads": n,
                         "specimen_accuracy": right / len(ids), "read_accuracy": float((pred == truth).mean())})
        print(name, "per read", round(float((pred == truth).mean()), 4), flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
