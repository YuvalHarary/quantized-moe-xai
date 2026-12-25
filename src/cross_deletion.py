#!/usr/bin/env python3
"""
Does the explanation given by one network hold in another?

Two networks may rank the 5-mers of a read differently and both be right about
their own decisions. This asks the functional question: when the 5-mers of a
read are removed in the order given by network B's explanation, how fast does
the output of network A fall? The measure is the deletion gain over random
order used for faithfulness (src/analyse_attribution.py): the area between the
normalized deletion curves under random order and under the given order. With
B = A it is the faithfulness of A's own explanation; with B a second training
of A it shows how much of an explanation carries over between trainings; with
B at another precision it shows what quantization adds to that.

    python src/cross_deletion.py --checkpoint checkpoints/a.pt \
        --explanations own=results/attribution_x/a_p0.npz retrained=results/attribution_x/b_p0.npz \
        --out results/cross_deletion/a.json
"""

import argparse
import json
import os

import numpy as np
import torch

from explain import PathScorer, load_tree
from tree import Dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", required=True, help="network A, whose output is measured")
    parser.add_argument("--explanations", nargs="+", required=True, help="name=attribution file of a network B")
    parser.add_argument("--encoded_dir", default="data/encoded")
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--points", type=int, default=21)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    device = torch.device("cuda")
    train_args = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["args"]
    data = Dataset(args.encoded_dir, args.genome_manifest, train_args["levels"], device)
    models, _ = load_tree(args.checkpoint, data, device)
    sources = {}
    for item in args.explanations:
        name, path = item.split("=", 1)
        sources[name] = np.load(path, allow_pickle=False)
    first = next(iter(sources.values()))
    read_index, labels = first["read_index"], first["labels"]
    for name, saved in sources.items():
        assert np.array_equal(saved["read_index"], read_index), f"{name}: explanations of other reads"
    generator = torch.Generator(device=device).manual_seed(0)
    names = list(sources) + ["random"]
    areas = {name: [] for name in names}
    with torch.no_grad():
        for row, read in enumerate(read_index):
            x = data.unpack(torch.tensor([int(read)], device=device))[0]
            present = torch.nonzero(x > 0).flatten()
            m = len(present)
            scorer = PathScorer(data, models, torch.from_numpy(labels[row]).to(device))
            orders = [torch.argsort(torch.from_numpy(saved["phi"][row].sum(1)).to(device)[present], descending=True)
                      for saved in sources.values()]
            orders.append(torch.randperm(m, device=device, generator=generator))
            counts = torch.linspace(0, m, args.points, device=device).round().long()
            batch = -torch.ones(len(orders), args.points, 1024, device=device)
            for o, order in enumerate(orders):
                rank = torch.empty_like(order)
                rank[order] = torch.arange(m, device=device)
                kept = ~(rank.unsqueeze(0) < counts.unsqueeze(1))                 # [points, m]: 5-mers still present
                batch[o][:, present] = kept.float() * 2 - 1
            curve = scorer(batch.view(-1, 1024)).sum(1).view(len(orders), args.points).double()
            span = curve[:, :1] - curve[:, -1:]
            if float(span.abs().min()) < 1e-9:
                continue
            norm = (curve - curve[:, -1:]) / span
            area = ((norm[:, 1:] + norm[:, :-1]).sum(1) / (2 * (args.points - 1))).cpu().numpy()
            for name, value in zip(names, area):
                areas[name].append(float(value))
    result = {"checkpoint": args.checkpoint, "bits": train_args["bits"], "seed": train_args["seed"], "reads": len(areas["random"])}
    random = np.array(areas["random"])
    for name in sources:
        gain = random - np.array(areas[name])
        result[name] = {"gain_median": float(np.median(gain)), "gain_mean": float(gain.mean()),
                        "share_of_reads_better_than_random": float((gain > 0).mean())}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(result, handle, indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
