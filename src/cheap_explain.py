#!/usr/bin/env python3
"""
Explanations an edge device can afford, measured against the Shapley reference.

The reference attribution of a read (src/explain.py, 512 permutations) costs
about 66,000 evaluations of the network, which no low-power device will spend
on a read. This script computes cheaper attributions of the same reads for the
same network and reports, for each, how close it is to the reference and how
faithful it is in its own right, together with its cost in evaluations.

  leave-one-out   the drop in the output when one present 5-mer is removed;
                  one evaluation per present 5-mer (about 130)
  shapley-N       the same permutation estimate as the reference with N
                  permutations (N = 2, 8, 32); N times the present 5-mers
  gradient        one forward and one backward pass through the network with
                  the straight-through estimator at the rounding and sign
                  functions, times the change of the input (the 5-mer present
                  against absent); about three evaluations

The cost of an explanation in energy is its number of evaluations times the
energy of a read (src/energy_model.py).

    python src/cheap_explain.py --checkpoint checkpoints/<name>.pt \
        --reference results/attribution/<name>_p0.npz --out results/cheap/<name>.json
"""

import argparse
import json
import os

import numpy as np
import torch

from analyse_attribution import spearman
from explain import PathScorer, faithfulness_curves, load_tree, shapley_read
from quant import LearnedStepQuantizer, QActivation, QLinear
from tree import Dataset


def leave_one_out(scorer, present):
    """Output with all present 5-mers minus output with one removed."""
    m = len(present)
    x = -torch.ones(m + 1, 1024, device=present.device)
    x[:, present] = 1.0
    x[torch.arange(m), present] = -1.0                 # row i lacks 5-mer i; the last row is the full read
    values = scorer(x).sum(1)
    return values[-1] - values[:-1]


def straight_through(models):
    """Put the rounding and sign functions in their straight-through form while
    normalization keeps its inference statistics."""
    for model in models:
        if model is None:
            continue
        model.eval()
        for module in model.modules():
            if isinstance(module, (QLinear, QActivation, LearnedStepQuantizer)):
                module.training = True


def gradient_attribution(scorer, present):
    x = -torch.ones(1, 1024, device=present.device)
    x[0, present] = 1.0
    x.requires_grad_(True)
    total = 0.0
    for model, local in scorer.steps:
        if model is not None:
            total = total + torch.log_softmax(model(x), dim=1)[0, local]
    (grad,) = torch.autograd.grad(total, x)
    return (grad[0, present] * 2.0).detach()            # present (+1) against absent (-1)


def gain_over_random(curves):
    """Deletion gain as in analyse_attribution: area under random order minus
    area under most-important-first, on curves normalized from 1 to 0."""
    c = curves[:, 0, :].double()
    span = c[:, :1] - c[:, -1:]
    if float(span[0].abs()) < 1e-9:
        return float("nan")
    norm = (c - c[:, -1:]) / span
    area = (norm[:, 1:] + norm[:, :-1]).sum(1) / (2 * (c.shape[1] - 1))
    return float(area[2] - area[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--reference", required=True, help="attribution file of the same network (explain.py)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--encoded_dir", default="data/encoded")
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--reads", type=int, default=468, help="how many of the reference reads to use")
    args = parser.parse_args()

    device = torch.device("cuda")
    train_args = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["args"]
    data = Dataset(args.encoded_dir, args.genome_manifest, train_args["levels"], device)
    models, _ = load_tree(args.checkpoint, data, device)
    ste_models, _ = load_tree(args.checkpoint, data, device)
    straight_through(ste_models.values())
    reference = np.load(args.reference)
    step = max(1, len(reference["read_index"]) // args.reads)
    rows = np.arange(0, len(reference["read_index"]), step)[:args.reads]
    generator = torch.Generator(device=device).manual_seed(1)

    methods = ["leave-one-out", "shapley-2", "shapley-8", "shapley-32", "gradient"]
    stats = {m: {"spearman": [], "top10": [], "gain": [], "evaluations": []} for m in methods}
    stats["reference"] = {"gain": []}
    for row in rows:
        read = torch.tensor(int(reference["read_index"][row]), device=device)
        x = data.unpack(read.view(1))[0]
        present = torch.nonzero(x > 0).flatten()
        m = len(present)
        if m < 14:
            continue
        ref = torch.from_numpy(reference["phi"][row].sum(1)).to(device)[present]
        scorer = PathScorer(data, models, data.labels[read])
        ste_scorer = PathScorer(data, ste_models, data.labels[read])
        with torch.no_grad():
            found = {"leave-one-out": (leave_one_out(scorer, present), m + 1)}
            for n in (2, 8, 32):
                phi, _, _ = shapley_read(scorer, present, n, generator)
                found[f"shapley-{n}"] = (phi.sum(1), n * m)
            stats["reference"]["gain"].append(gain_over_random(faithfulness_curves(scorer, present, ref, generator)))
        found["gradient"] = (gradient_attribution(ste_scorer, present), 3)
        top_ref = set(torch.argsort(ref, descending=True)[:10].tolist())
        for name, (phi, cost) in found.items():
            stats[name]["spearman"].append(spearman(phi.cpu().numpy().astype(np.float64), ref.cpu().numpy().astype(np.float64)))
            stats[name]["top10"].append(len(top_ref & set(torch.argsort(phi, descending=True)[:10].tolist())) / 10)
            with torch.no_grad():
                stats[name]["gain"].append(gain_over_random(faithfulness_curves(scorer, present, phi, generator)))
            stats[name]["evaluations"].append(cost)

    result = {"checkpoint": args.checkpoint, "bits": train_args["bits"], "hidden": train_args["hidden"],
              "reads": len(stats["gradient"]["spearman"]),
              "reference": {"permutations": 512, "evaluations": 512 * 130,
                            "deletion_gain": float(np.nanmean(stats["reference"]["gain"]))},
              "methods": {name: {"agreement_with_reference": float(np.nanmean(stats[name]["spearman"])),
                                 "top10_shared_with_reference": float(np.mean(stats[name]["top10"])),
                                 "deletion_gain": float(np.nanmean(stats[name]["gain"])),
                                 "evaluations": float(np.mean(stats[name]["evaluations"]))}
                          for name in methods}}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(result, handle, indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
