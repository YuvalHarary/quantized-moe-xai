#!/usr/bin/env python3
"""
Placement of viruses the tree has never seen.

The large dataset holds species that are absent from the main dataset on which
the tree was trained, in the same 24 families. Their reads are given to the
trained tree, which cannot name the species but can still be right about the
genome type and the family. Two questions:

  placement   how often are reads of an unseen species assigned to the correct
              genome type and family, per read and per specimen?
  novelty     does the tree's confidence reveal that the species is unknown?
              The margin at the species gate of unseen-species reads is
              compared with that of held-out reads of known species; the area
              under the ROC curve is the probability that a known-species read
              has the larger margin.

Runs on the CPU: only gate networks along each read's hard path are evaluated.
"""

import argparse
import csv
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from explain import load_tree
from tree import GENOME_TYPE, Dataset

NEG = float("-inf")


def auroc(positive, negative):
    """Probability that a positive scores above a negative (ties count half)."""
    values = np.concatenate([positive, negative])
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values))
    ranks[order] = np.arange(1, len(values) + 1)
    # average ranks over ties
    sorted_values = values[order]
    start = 0
    for end in range(1, len(values) + 1):
        if end == len(values) or sorted_values[end] != sorted_values[start]:
            ranks[order[start:end]] = (start + 1 + end) / 2
            start = end
    return float((ranks[:len(positive)].sum() - len(positive) * (len(positive) + 1) / 2)
                 / (len(positive) * len(negative)))


@torch.no_grad()
def hard_path(data, models, x):
    """Hard gating on reads x. Returns predictions [n, 3] and gate margins [n, 3]."""
    n = x.shape[0]
    pred = torch.zeros(n, 3, dtype=torch.long)
    margin = torch.zeros(n, 3, dtype=torch.float64)
    parent = torch.full((n,), -1, dtype=torch.long)
    for depth in range(3):
        width = len(data.names[data.levels[depth]])
        logp = torch.full((n, width), NEG, dtype=torch.float64)
        for value in parent.unique().tolist():
            rows = torch.nonzero(parent == value).flatten()
            model = models[(depth, value)]
            children = (torch.arange(width) if depth == 0
                        else torch.nonzero(data.parent[depth] == value).flatten())
            if model is None:
                logp[rows[:, None], children[None, :]] = 0.0
            else:
                logp[rows[:, None], children[None, :]] = F.log_softmax(model.exact_logits(x[rows]), dim=1)
        best_value, best = logp.max(dim=1)
        second = logp.scatter(1, best[:, None], NEG).max(dim=1).values
        pred[:, depth] = best
        margin[:, depth] = (best_value - second).nan_to_num(posinf=1e4).clamp_max(1e4)
        parent = best
    return pred, margin


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--encoded_dir", default="data/encoded")
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--large_encoded_dir", default="data/encoded_full")
    parser.add_argument("--large_genome_manifest", default="data/manifests/genome_manifest_full.csv")
    parser.add_argument("--reads_per_specimen", type=int, default=200)
    parser.add_argument("--known_reads", type=int, default=100000)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    device = torch.device("cpu")
    train_args = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["args"]
    data = Dataset(args.encoded_dir, args.genome_manifest, train_args["levels"], device)
    models, _ = load_tree(args.checkpoint, data, device)
    known_species = set(data.names["species"])
    family_index = {name: i for i, name in enumerate(data.names["family"])}
    gtype_index = {name: i for i, name in enumerate(data.names["gtype"])}
    rng = np.random.default_rng(0)

    # ---- reads of species absent from the training taxonomy ----
    with open(args.large_genome_manifest) as handle:
        moltype = {row["accession"]: row["moltype"] for row in csv.DictReader(handle)}
    with open(os.path.join(args.large_encoded_dir, "index.csv")) as handle:
        specimens = [row for row in csv.DictReader(handle) if row["species"] not in known_species]
    kmers = np.load(os.path.join(args.large_encoded_dir, "kmers.npy"), mmap_mode="r")
    shifts = torch.arange(7, -1, -1, dtype=torch.uint8)
    rows, spec_of, truth = [], [], []
    for s, specimen in enumerate(specimens):
        first, count = int(specimen["first_read"]), int(specimen["n_reads"])
        take = np.sort(rng.choice(count, size=min(args.reads_per_specimen, count), replace=False)) + first
        rows.append(take)
        spec_of.append(np.full(len(take), s))
        truth.append((gtype_index[GENOME_TYPE[moltype[specimen["accession"]]]], family_index[specimen["family"]]))
    rows, spec_of = np.concatenate(rows), np.concatenate(spec_of)
    packed = torch.from_numpy(np.asarray(kmers[rows]))
    x_new = (((packed.unsqueeze(-1) >> shifts) & 1).reshape(len(rows), -1).float() * 2 - 1)
    truth = np.array(truth)[spec_of]

    pred_new, margin_new = [], []
    for start in range(0, len(x_new), 16384):
        p, m = hard_path(data, models, x_new[start:start + 16384])
        pred_new.append(p)
        margin_new.append(m)
    pred_new, margin_new = torch.cat(pred_new).numpy(), torch.cat(margin_new).numpy()

    # ---- held-out reads of known species, for comparison ----
    test = torch.nonzero(data.fold == train_args["fold"]).flatten().numpy()
    pick = torch.from_numpy(np.sort(rng.choice(test, size=min(args.known_reads, len(test)), replace=False)))
    pred_known, margin_known = [], []
    for start in range(0, len(pick), 16384):
        p, m = hard_path(data, models, data.unpack(pick[start:start + 16384]))
        pred_known.append(p)
        margin_known.append(m)
    pred_known, margin_known = torch.cat(pred_known).numpy(), torch.cat(margin_known).numpy()
    labels_known = data.labels[pick].numpy()

    def specimen_vote(pred, depth):
        correct = 0
        ids = np.unique(spec_of)
        for s in ids:
            mine = spec_of == s
            votes = np.bincount(pred[mine, depth])
            correct += votes.argmax() == truth[mine, depth][0]
        return correct / len(ids)

    species_new = {s["species"] for s in specimens}
    result = {
        "checkpoint": args.checkpoint, "bits": train_args["bits"], "fold": train_args["fold"],
        "seed": train_args["seed"],
        "unseen_species": len(species_new), "unseen_specimens": len(specimens), "unseen_reads": int(len(rows)),
        "placement_per_read": {"genome_type": float((pred_new[:, 0] == truth[:, 0]).mean()),
                               "family": float((pred_new[:, 1] == truth[:, 1]).mean())},
        "placement_per_specimen": {"genome_type": float(specimen_vote(pred_new, 0)),
                                   "family": float(specimen_vote(pred_new, 1))},
        "known_species_per_read": {"genome_type": float((pred_known[:, 0] == labels_known[:, 0]).mean()),
                                   "family": float((pred_known[:, 1] == labels_known[:, 1]).mean()),
                                   "species": float((pred_known[:, 2] == labels_known[:, 2]).mean())},
        # Is a known-species read more confident at the species gate than an unseen-species read?
        "novelty_auroc": {"species_gate_margin": auroc(margin_known[:, 2], margin_new[:, 2]),
                          "smallest_gate_margin": auroc(margin_known.min(1), margin_new.min(1)),
                          "family_gate_margin": auroc(margin_known[:, 1], margin_new[:, 1])},
        "median_species_gate_margin": {"known": float(np.median(margin_known[:, 2])),
                                       "unseen": float(np.median(margin_new[:, 2]))},
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(result, handle, indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
