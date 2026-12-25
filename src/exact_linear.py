#!/usr/bin/env python3
"""
The exact attribution of a linear species network against the sampled one.

A network with no hidden layer scores a class by a sum over the 5-mers of the
read, so the Shapley value of a present 5-mer for that score is known without
any evaluation: twice its weight (switching the 5-mer on moves its input from
-1 to +1). The reference attributions of this work (src/explain.py) are of
the log-probability of the true class, which adds the normalization over the
classes of the node and is no longer a sum. For a tree whose species networks
are linear this compares, read by read, the sampled Shapley values of the
species network's log-probability with

  weight        twice the weight of the true class: exact for the score,
                read from memory, no evaluation
  centred       twice the weight of the true class minus the weights of all
                classes averaged with their probabilities on the read: the
                first-order attribution of the log-probability, one
                evaluation of the network

and reports the rank correlation over a read's present 5-mers and the overlap
of the ten strongest, averaged over reads. The same is given against the
attribution of the whole path (the sum over the three levels), which shows
how much of a read's explanation the species network alone carries.

    python src/exact_linear.py --checkpoint checkpoints/a.pt --attribution results/attribution_x/a_p0.npz --out results/exact_linear/a.json
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from analyse_attribution import spearman
from explain import load_tree
from tree import Dataset


def top_overlap(a, b, k=10):
    k = min(k, len(a))
    return len(set(np.argsort(-np.abs(a))[:k]) & set(np.argsort(-np.abs(b))[:k])) / k


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--attribution", required=True)
    parser.add_argument("--encoded_dir", default="data/encoded")
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    device = torch.device("cuda")
    saved = np.load(args.attribution, allow_pickle=False)
    meta = json.loads(str(saved["meta"]))
    train_args = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["args"]
    data = Dataset(args.encoded_dir, args.genome_manifest, meta["levels"], device)
    models, _ = load_tree(args.checkpoint, data, device)
    phi, read_index, labels = saved["phi"], saved["read_index"], saved["labels"]

    keys = ("weight_vs_species", "centred_vs_species", "weight_vs_path", "centred_vs_path", "species_vs_path")
    rho = {key: [] for key in keys}
    overlap = {key: [] for key in keys}
    worst_check, used = 0.0, 0
    with torch.no_grad():
        for row, read in enumerate(read_index):
            family = int(labels[row, 1])
            model = models[(2, family)]
            if model is None:
                continue                                      # a family with one species: no decision
            assert len(model.hidden) == 0, "the species networks of this tree are not linear"
            children = torch.nonzero(data.parent[2] == family).flatten()
            local = int(torch.nonzero(children == int(labels[row, 2])).flatten()[0])
            x = data.unpack(torch.tensor([int(read)], device=device))
            present = torch.nonzero(x[0] > 0).flatten()
            weight = model.out.quantized_weight().double() * float(model.log_scale.exp())      # [classes, 1024]
            exact = 2 * weight[local, present]
            prob = F.softmax(model(x).double(), dim=1)[0]
            centred = 2 * (weight[local, present] - prob @ weight[:, present])
            # The weight really is the change of the score when the 5-mer is switched off.
            off = x.repeat(len(present), 1)
            off[torch.arange(len(present)), present] = -1
            worst_check = max(worst_check, float((model(x)[0, local] - model(off)[:, local] - exact).abs().max()))

            exact, centred = exact.cpu().numpy(), centred.cpu().numpy()
            where = present.cpu().numpy()
            species, path = phi[row, where, 2].astype(np.float64), phi[row, where].sum(1).astype(np.float64)
            for key, (a, b) in (("weight_vs_species", (exact, species)), ("centred_vs_species", (centred, species)),
                                ("weight_vs_path", (exact, path)), ("centred_vs_path", (centred, path)),
                                ("species_vs_path", (species, path))):
                rho[key].append(spearman(a, b))
                overlap[key].append(top_overlap(a, b))
            used += 1

    result = {"checkpoint": args.checkpoint, "attribution": args.attribution, "bits": train_args["bits"],
              "node_args_species": (torch.load(args.checkpoint, map_location="cpu", weights_only=False).get("node_args") or {}).get("2:0"),
              "reads": used, "permutations": meta["permutations"], "largest_error_of_the_exact_value": worst_check}
    for key in keys:
        result[key] = {"spearman_mean": float(np.nanmean(rho[key])), "spearman_median": float(np.nanmedian(rho[key])),
                       "top10_overlap_mean": float(np.mean(overlap[key]))}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(result, handle, indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
