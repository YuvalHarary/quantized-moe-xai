#!/usr/bin/env python3
"""
Shapley attribution of a tree's decisions to the 5-mers of a read.

A read is 1024 bits, one per 5-mer. The Shapley value of a 5-mer present in
the read is its mean contribution to an output score, averaged over all
orders in which the read's 5-mers can be switched on, starting from the empty
read. Absent 5-mers get no attribution: the baseline is the all-absent vector,
so they never change. A read has about 130 present 5-mers, so each
permutation needs about 130 network evaluations, not 1024.

The estimator evaluates the network exactly as deployed at its bit width
(sign activations, quantized weights); nothing is linearized or smoothed, so
the same code attributes a 32-bit and a 1-bit network.

The attributed outputs are the log-probabilities of the true class at each
node on the read's true path, one column per level. Shapley values are linear
in the output, so the attribution of the true leaf's log-probability is the
sum of the columns; that leaf log-probability is the same number under hard
gating along the true path and under soft gating.

Efficiency holds by construction: the attributions of a read sum to
f(read) - f(empty read), which the script checks.

--reference read replaces the empty read by other reads. Every permutation draws one read of another species of the
same fold; the 5-mers of the explained read start from the values they have in that read (switched on from there, not
from absent) and are switched on one by one, the 5-mers that the read does not contain stay absent. The attribution
is the mean over the draws, and the attributions of a read sum to f(read) minus the mean of f over the drawn reads.
The default (--reference empty) is the reference of the paper and is unchanged.
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from quant import QMLP
from tree import Dataset


def load_tree(checkpoint_path, data, device):
    """Rebuild the classifiers of a checkpoint. Returns {(depth, parent): model}."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    args = checkpoint["args"]
    assert checkpoint["names"] == data.names, "checkpoint and dataset disagree on class names"
    # A composed tree (src/compose_checkpoint.py) records the width and precision of each network.
    node_args = checkpoint.get("node_args", {})
    models = {}
    for depth, parent, children in data.nodes():
        key = f"{depth}:{parent}"
        if key not in checkpoint["models"]:
            models[(depth, parent)] = None
            continue
        spec = node_args.get(key, args)
        model = QMLP(1024, spec["hidden"], len(children), spec["bits"]).to(device)
        # Quantizers are marked initialised by the saved buffers.
        model.load_state_dict(checkpoint["models"][key])
        models[(depth, parent)] = model.eval()
    return models, args


class PathScorer:
    """Scores of the true class along a read's true path, for batches of
    masked versions of that read."""

    def __init__(self, data, models, labels):
        self.data, self.models = data, models
        self.steps = []   # (model, local index of the true child) per depth
        for depth in range(len(data.levels)):
            parent = -1 if depth == 0 else int(labels[depth - 1])
            children = torch.nonzero(data.parent[depth] == parent).flatten() if depth else \
                torch.arange(len(data.names[data.levels[0]]), device=data.device)
            local = int(torch.nonzero(children == int(labels[depth])).flatten()[0])
            self.steps.append((models[(depth, parent)], local))

    @torch.no_grad()
    def __call__(self, x):
        """x: [n, 1024] of +1/-1. Returns [n, depths] log-probabilities of the
        true class at each node of the true path."""
        out = []
        for model, local in self.steps:
            if model is None:
                out.append(torch.zeros(x.shape[0], device=x.device))
            else:
                out.append(F.log_softmax(model(x), dim=1)[:, local])
        return torch.stack(out, dim=1)


@torch.no_grad()
def shapley_read(scorer, present, permutations, generator, batch=32768, background=None, allowed=None):
    """Permutation-sampling Shapley values of one read.

    present: indices of the read's set bits. Returns (phi [m, depths], f_full
    [depths], f_empty [depths]) in the order of `present`.
    Antithetic pairs: every permutation is used forwards and reversed, which
    halves the variance at no extra cost in evaluations per sample.

    background: optional [n, 1024] tensor of +1/-1 reads, with `allowed` the rows that may be drawn for this read.
    Each permutation (with its reversal) then starts from one drawn read instead of the empty read, and the returned
    f_empty is the mean of f over the drawn reads, so that the attributions still sum to f_full - f_empty.
    """
    device = present.device
    m = len(present)
    depths = len(scorer.steps)
    phi = torch.zeros(m, depths, device=device)
    empty = -torch.ones(1, 1024, device=device)
    f_empty = scorer(empty)[0]
    full = empty.clone()
    full[0, present] = 1.0
    f_full = scorer(full)[0]
    f_start_sum = torch.zeros(depths, device=device)

    done = 0
    per_chunk = max(1, batch // max(m, 1))
    while done < permutations:
        count = min(per_chunk, (permutations - done + 1) // 2)
        order = torch.argsort(torch.rand(count, m, device=device, generator=generator), dim=1)
        order = torch.cat([order, order.flip(1)], dim=0)            # antithetic pairs
        rows = order.shape[0]
        # rank[p, j] = position of feature j in permutation p
        rank = torch.empty_like(order)
        rank.scatter_(1, order, torch.arange(m, device=device).expand(rows, m))
        # prefix k of permutation p has features with rank < k switched on, k = 1..m
        steps = torch.arange(1, m + 1, device=device).view(1, m, 1)
        on = rank.unsqueeze(1) < steps                               # [rows, m steps, m features]
        x = -torch.ones(rows * m, 1024, device=device)
        if background is None:
            x[:, present] = on.reshape(rows * m, m).float() * 2 - 1
            start = f_empty.expand(rows, 1, depths)
        else:
            drawn = allowed[torch.randint(len(allowed), (count,), device=device, generator=generator)]
            ref = background[drawn][:, present]                      # the read's 5-mers in the drawn reads: +1 or -1
            ref = torch.cat([ref, ref], dim=0)                       # the reversed permutation shares the drawn read
            x[:, present] = torch.where(on, torch.ones((), device=device), ref.unsqueeze(1)).reshape(rows * m, m)
            base = -torch.ones(rows, 1024, device=device)
            base[:, present] = ref
            f_start = scorer(base)                                   # [rows, depths]
            f_start_sum += f_start.sum(0)
            start = f_start.unsqueeze(1)
        values = scorer(x).view(rows, m, depths)                     # value after each step
        previous = torch.cat([start, values[:, :-1]], dim=1)
        marginal = values - previous                                 # contribution of the feature added at each step
        phi.index_add_(0, order.reshape(-1), marginal.reshape(rows * m, depths))
        done += rows
    if background is not None:
        f_empty = f_start_sum / done
    return phi / done, f_full, f_empty


@torch.no_grad()
def faithfulness_curves(scorer, present, phi_leaf, generator, points=21):
    """Leaf log-probability as 5-mers are removed from the read (deletion) or
    added to the empty read (insertion), in three orders: most important first
    by the attribution, least important first, and random.

    Returns [3 orders, 2 modes, points]: the curve sampled at `points` evenly
    spaced fractions of the read's 5-mers, from none to all of them changed.
    A faithful attribution makes the most-important-first deletion curve fall
    fastest and the insertion curve rise fastest, each relative to random.
    """
    device = present.device
    m = len(present)
    orders = [torch.argsort(phi_leaf, descending=True), torch.argsort(phi_leaf),
              torch.randperm(m, device=device, generator=generator)]
    counts = torch.linspace(0, m, points, device=device).round().long()      # 5-mers changed at each point
    out = torch.zeros(3, 2, points, device=device)
    for o, order in enumerate(orders):
        rank = torch.empty_like(order)
        rank[order] = torch.arange(m, device=device)
        changed = rank.unsqueeze(0) < counts.unsqueeze(1)                       # [points, m]
        for mode in range(2):
            x = -torch.ones(points, 1024, device=device)
            keep = ~changed if mode == 0 else changed                          # deletion / insertion
            x[:, present] = keep.float() * 2 - 1
            out[o, mode] = scorer(x).sum(1)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--encoded_dir", default="data/encoded")
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--reads_per_leaf", type=int, default=4,
                        help="test reads explained per leaf class, drawn from different specimens")
    parser.add_argument("--permutations", type=int, default=256)
    parser.add_argument("--read_seed", type=int, default=0,
                        help="selects the reads; keep it fixed to explain the same reads at every bit width")
    parser.add_argument("--perm_seed", type=int, default=0)
    parser.add_argument("--target", choices=["true", "predicted"], default="true",
                        help="explain the true class along the true path (default), or the class the tree "
                             "chooses under hard gating along the path it takes")
    parser.add_argument("--reference", choices=["empty", "read"], default="empty",
                        help="state of the 5-mers before they are switched on: absent (default, the paper) or their values in "
                             "reads of other species of the fold, one drawn read per permutation")
    parser.add_argument("--background_reads", type=int, default=20000,
                        help="size of the pool of test reads of the fold from which the other reads are drawn (--reference read)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    device = torch.device("cuda")
    checkpoint_args = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["args"]
    data = Dataset(args.encoded_dir, args.genome_manifest, checkpoint_args["levels"], device)
    models, train_args = load_tree(args.checkpoint, data, device)
    leaf = len(data.levels) - 1

    # The same reads for every checkpoint of a fold: chosen from the read seed
    # and the fold only, never from the model.
    chooser = np.random.default_rng(1000 * args.read_seed + train_args["fold"])
    test = torch.nonzero(data.fold == train_args["fold"]).flatten().cpu().numpy()
    leaf_of = data.labels[:, leaf].cpu().numpy()[test]
    picked = []
    for cls in range(len(data.names[data.levels[leaf]])):
        pool = test[leaf_of == cls]
        if len(pool):
            picked.extend(chooser.choice(pool, size=min(args.reads_per_leaf, len(pool)), replace=False).tolist())
    picked = torch.tensor(sorted(picked), device=device)
    explained = data.labels[picked]
    if args.target == "predicted":
        from reject_root import classify           # imported here: reject_root imports this module
        with torch.no_grad():
            species, family, _, _ = classify(models, data, data.unpack(picked))
        explained = torch.stack([data.parent[1][family], family, species], dim=1)

    background = background_species = None
    if args.reference == "read":
        # The pool depends on the read seed and the fold only, so every model of a fold draws from the same reads.
        pool_chooser = np.random.default_rng(1000 * args.read_seed + train_args["fold"] + 4242)
        pool = torch.tensor(pool_chooser.choice(test, size=min(args.background_reads, len(test)), replace=False), device=device)
        background = data.unpack(pool)
        background_species = data.labels[pool, leaf]

    generator = torch.Generator(device=device).manual_seed(args.perm_seed)
    phi_all = np.zeros((len(picked), 1024, len(data.levels)), dtype=np.float32)
    f_full_all = np.zeros((len(picked), len(data.levels)), dtype=np.float32)
    f_empty_all = np.zeros_like(f_full_all)
    curves_all = np.zeros((len(picked), 3, 2, 21), dtype=np.float32)
    curve_generator = torch.Generator(device=device).manual_seed(args.read_seed)
    started = time.time()
    worst_gap = 0.0
    for row, read in enumerate(picked):
        x = data.unpack(read.view(1))[0]
        present = torch.nonzero(x > 0).flatten()
        scorer = PathScorer(data, models, explained[row])
        allowed = None if background is None else torch.nonzero(background_species != explained[row, leaf]).flatten()
        phi, f_full, f_empty = shapley_read(scorer, present, args.permutations, generator, background=background, allowed=allowed)
        # Efficiency: attributions sum to f(read) - f(empty).
        worst_gap = max(worst_gap, float((phi.sum(0) - (f_full - f_empty)).abs().max()))
        phi_all[row, present.cpu().numpy()] = phi.cpu().numpy()
        f_full_all[row], f_empty_all[row] = f_full.cpu().numpy(), f_empty.cpu().numpy()
        curves_all[row] = faithfulness_curves(scorer, present, phi.sum(1), curve_generator).cpu().numpy()
    seconds = time.time() - started

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(
        args.out, phi=phi_all, f_full=f_full_all, f_empty=f_empty_all, curves=curves_all,
        read_index=picked.cpu().numpy(), labels=explained.cpu().numpy(), true_labels=data.labels[picked].cpu().numpy(),
        specimen=data.read_specimen[picked].cpu().numpy(),
        meta=json.dumps({"checkpoint": args.checkpoint, "levels": data.levels, "bits": train_args["bits"],
                         "fold": train_args["fold"], "seed": train_args["seed"],
                         "permutations": args.permutations, "read_seed": args.read_seed,
                         "perm_seed": args.perm_seed, "reads": len(picked), "seconds": seconds, "target": args.target,
                         "reference": args.reference, "background_reads": args.background_reads if args.reference == "read" else 0,
                         "efficiency_gap": worst_gap}))
    print(f"explained {len(picked)} reads in {seconds:.0f} s "
          f"({seconds / len(picked) * 1000:.0f} ms per read); efficiency gap {worst_gap:.2e}")


if __name__ == "__main__":
    main()
