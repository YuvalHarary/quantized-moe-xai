#!/usr/bin/env python3
"""
How clear is the decision path of a read under each gating regime?

Hard gating decides along one path of three networks, so its decision is
explained by three attributions. Soft gating decides on the product of the
gate probabilities over every path, so its decision rests on a distribution
over the leaves, and explaining it involves every network that distribution
gives weight to. This measures that distribution on the test reads of a
checkpoint:

  path entropy       entropy, in bits, of the probability over the leaves;
                     2 to its power is the effective number of paths
  mass on hard path  the probability soft gating gives the leaf that hard
                     gating chooses
  leaves for 90%     the fewest leaves that hold 90% of the probability, and
                     the networks that have to be evaluated to reach them
  top-2 beam         the probability held by the leaves that top-2 gating
                     keeps, and the entropy among them
  gate entropies     entropy of each of the three gates on the hard path

Every figure is a mean over the test reads, and also over the reads hard
gating gets right and over those it gets wrong. Output layers are evaluated on
integer codes, as in src/evaluate_tree.py.

    python src/path_clarity.py --checkpoint checkpoints/a.pt --out results/path_clarity/a.json
"""

import argparse
import json
import math
import os

import torch
import torch.nn.functional as F

from evaluate_tree import NEG, top_two
from explain import load_tree
from tree import Dataset


def entropy_bits(logp):
    """Entropy in bits of rows of log-probabilities (-inf where a class is excluded)."""
    p = logp.exp()
    return -(p * logp.masked_fill(p == 0, 0.0)).sum(1) / math.log(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--encoded_dir", default="data/encoded")
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch", type=int, default=16384)
    parser.add_argument("--max_reads", type=int, default=1000000, help="test reads used, evenly spaced (0: all)")
    args = parser.parse_args()

    device = torch.device("cuda")
    train_args = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["args"]
    data = Dataset(args.encoded_dir, args.genome_manifest, train_args["levels"], device)
    assert len(data.levels) == 3, "written for a three-level tree"
    models, _ = load_tree(args.checkpoint, data, device)
    nodes = data.nodes()
    test = torch.nonzero(data.fold == train_args["fold"]).flatten()
    if args.max_reads and len(test) > args.max_reads:
        test = test[torch.linspace(0, len(test) - 1, args.max_reads, device=device).long()]
    widths = [len(data.names[level]) for level in data.levels]
    parent1, parent2 = data.parent[1], data.parent[2]          # family -> gtype, species -> family
    # Which genome types and families have a network of their own (a node with one child has none).
    has_net1 = torch.tensor([models.get((1, g)) is not None for g in range(widths[0])], device=device)
    has_net2 = torch.tensor([models.get((2, f)) is not None for f in range(widths[1])], device=device)

    member2 = F.one_hot(parent2, widths[1]).double()           # [species, families]
    member1 = F.one_hot(parent1, widths[0]).double()           # [families, genome types]

    keys = ("path_entropy_bits", "effective_paths", "mass_on_hard_path", "hard_path_holds_half", "hard_path_holds_90",
            "leaves_for_90", "networks_for_90", "top2_mass", "top2_entropy_bits",
            "gate1_entropy_bits", "gate2_entropy_bits", "gate3_entropy_bits")
    sums = {group: {key: 0.0 for key in keys} for group in ("all", "hard_right", "hard_wrong")}
    counts = {group: 0 for group in sums}
    with torch.no_grad():
        for start in range(0, len(test), args.batch):
            index = test[start:start + args.batch]
            x = data.unpack(index)
            b = x.shape[0]
            cond = []
            for depth in range(3):
                logp = torch.zeros(b, widths[depth], device=device, dtype=torch.float64)
                for d, parent, children in nodes:
                    if d == depth and models[(d, parent)] is not None:
                        logp[:, children] = F.log_softmax(models[(d, parent)].exact_logits(x), dim=1)
                cond.append(logp)
            joint1 = cond[0]
            joint2 = joint1[:, parent1] + cond[1]
            joint3 = joint2[:, parent2] + cond[2]
            p3 = joint3.exp()

            # The hard path and the entropy of each of its gates.
            h1 = joint1.argmax(1)
            fam_scores = cond[1].masked_fill(parent1.unsqueeze(0) != h1.unsqueeze(1), NEG)
            h2 = fam_scores.argmax(1)
            sp_scores = cond[2].masked_fill(parent2.unsqueeze(0) != h2.unsqueeze(1), NEG)
            h3 = sp_scores.argmax(1)
            mass_hard = p3.gather(1, h3[:, None])[:, 0]

            # Fewest leaves holding 90% of the probability, and the networks on their paths.
            ordered, order = p3.sort(dim=1, descending=True)
            needed = ((ordered.cumsum(1) < 0.9).sum(1) + 1).clamp_max(widths[2])
            kept = torch.zeros_like(p3, dtype=torch.bool)
            kept.scatter_(1, order, torch.arange(widths[2], device=device).unsqueeze(0) < needed.unsqueeze(1))
            fam_kept = (kept.double() @ member2) > 0               # families with a kept leaf
            gt_kept = (fam_kept.double() @ member1) > 0            # genome types with a kept family
            networks = 1 + (gt_kept & has_net1).sum(1) + (fam_kept & has_net2).sum(1)

            # The leaves that top-2 gating keeps.
            top1 = top_two(joint1)
            allowed1 = (parent1.view(1, -1, 1) == top1.unsqueeze(1)).any(2)
            top2 = top_two(joint2.masked_fill(~allowed1, NEG))
            allowed2 = (parent2.view(1, -1, 1) == top2.unsqueeze(1)).any(2)
            beam = joint3.masked_fill(~allowed2, NEG)
            beam_mass = beam.exp().sum(1)

            entropy = entropy_bits(joint3)
            values = {
                "path_entropy_bits": entropy, "effective_paths": 2.0 ** entropy, "mass_on_hard_path": mass_hard,
                "hard_path_holds_half": (mass_hard >= 0.5).double(), "hard_path_holds_90": (mass_hard >= 0.9).double(),
                "leaves_for_90": needed.double(), "networks_for_90": networks.double(),
                "top2_mass": beam_mass, "top2_entropy_bits": entropy_bits(beam - beam_mass.log().unsqueeze(1)),
                "gate1_entropy_bits": entropy_bits(joint1),
                "gate2_entropy_bits": entropy_bits(F.log_softmax(fam_scores, dim=1)),
                "gate3_entropy_bits": entropy_bits(F.log_softmax(sp_scores, dim=1)),
            }
            right = h3 == data.labels[index][:, 2]
            for group, mask in (("all", torch.ones_like(right)), ("hard_right", right), ("hard_wrong", ~right)):
                counts[group] += int(mask.sum())
                for key in keys:
                    sums[group][key] += float(values[key][mask].sum())

    result = {"checkpoint": args.checkpoint, "bits": train_args["bits"], "fold": train_args["fold"],
              "seed": train_args["seed"], "hidden": train_args["hidden"], "reads": counts["all"],
              "classifiers": sum(m is not None for m in models.values()),
              "hard_accuracy": counts["hard_right"] / counts["all"]}
    for group in sums:
        result[group] = {key: sums[group][key] / max(counts[group], 1) for key in keys}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(result, handle, indent=1)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in result["all"].items()}))


if __name__ == "__main__":
    main()
