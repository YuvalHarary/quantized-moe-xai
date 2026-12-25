#!/usr/bin/env python3
"""
Per-read record of a trained tree on its test fold, under every gating regime.

One pass over the test reads of a checkpoint writes, for every read, what each
gating regime predicts and how confident each gate was. All later analyses
(accuracy per species and family, risk against coverage, energy per decision,
adaptive gating at any threshold) are computed from this file without touching
the network again.

Gating regimes:
  hard      every gate takes its best branch; 1 classifier per level
  soft      leaf with the largest product of gate probabilities; every
            classifier is evaluated
  beam      the best one or two partial paths are kept after each gate. With
            widths (w1, w2) after the first and second gate the tree evaluates
            1 + w1 + w2 classifiers. (1, 1) is hard gating and (2, 2) is top-2
            gating; the adaptive regime chooses each width from the gate's
            margin, which is why all four combinations are stored.

Margins are differences of log-probability between the best and the
second-best candidate, so a small margin is a contested decision. Output
layers are evaluated on integer codes (QMLP.exact_logits), so that two classes
with the same integer score have a margin of exactly zero: a tie. Ties are
broken towards the lowest class index.

Written for a three-level tree.
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from explain import load_tree
from tree import Dataset

NEG = float("-inf")


def gap(logp):
    """Best minus second-best value along the last axis, and the best index.
    Among equal best values the lowest class index wins, everywhere."""
    best_value, best = logp.max(dim=-1)
    rest = logp.scatter(-1, best.unsqueeze(-1), NEG)
    return best_value - rest.max(dim=-1).values, best


def top_two(logp):
    """Indices of the best and second-best value, ties to the lowest index."""
    first = logp.argmax(dim=-1)
    second = logp.scatter(-1, first.unsqueeze(-1), NEG).argmax(dim=-1)
    return torch.stack([first, second], dim=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--encoded_dir", default="data/encoded")
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch", type=int, default=16384)
    parser.add_argument("--split", choices=["test", "val"], default="test",
                        help="val: the validation fold of the run (the fold after the test fold), "
                             "from which a deployed node would fix its thresholds")
    args = parser.parse_args()

    device = torch.device("cuda")
    train_args = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["args"]
    data = Dataset(args.encoded_dir, args.genome_manifest, train_args["levels"], device)
    assert len(data.levels) == 3, "the beam record is written for a three-level tree"
    models, _ = load_tree(args.checkpoint, data, device)
    nodes = data.nodes()
    fold = train_args["fold"] if args.split == "test" else (train_args["fold"] + 1) % train_args["k_folds"]
    test = torch.nonzero(data.fold == fold).flatten()
    n = len(test)
    widths = [len(data.names[level]) for level in data.levels]
    parent1, parent2 = data.parent[1], data.parent[2]          # family -> gtype, species -> family

    out = {
        "truth": np.zeros((n, 3), np.int16), "specimen": np.zeros(n, np.int32),
        "hard": np.zeros((n, 3), np.int16), "soft": np.zeros(n, np.int16),
        "beam": np.zeros((n, 2, 2), np.int16),                 # leaf prediction for widths (w1, w2)
        "gate_prob": np.zeros((n, 3), np.float16),             # probability of the branch hard gating took
        "gate_margin": np.zeros((n, 3), np.float16),           # margin of each gate on the hard path
        "tied": np.zeros((n, 3), np.bool_),                    # gate margin exactly zero, before rounding to 16 bits
        "m1": np.zeros(n, np.float16),                         # margin after gate 1 (decides w1)
        "m2": np.zeros((n, 2), np.float16),                    # margin after gate 2, for w1 = 1 and w1 = 2
        "soft_logp": np.zeros(n, np.float16), "soft_margin": np.zeros(n, np.float16),
    }
    started = time.time()
    with torch.no_grad():
        for start in range(0, n, args.batch):
            rows = slice(start, start + args.batch)
            index = test[rows]
            x = data.unpack(index)
            b = x.shape[0]
            # Conditional log-probabilities of every class of every level.
            cond = []
            for depth in range(3):
                logp = torch.zeros(b, widths[depth], device=device, dtype=torch.float64)
                for d, parent, children in nodes:
                    if d == depth and models[(d, parent)] is not None:
                        logp[:, children] = F.log_softmax(models[(d, parent)].exact_logits(x), dim=1)
                cond.append(logp)
            joint1 = cond[0]                                    # [b, gtypes]
            joint2 = joint1[:, parent1] + cond[1]               # [b, families]
            joint3 = joint2[:, parent2] + cond[2]               # [b, species]

            # ---- soft ----
            soft_gap, soft_pred = gap(joint3)
            # ---- gate 1 ----
            m1, g1 = gap(joint1)
            top1 = top_two(joint1)                              # best two genome types
            # ---- gate 2, for beam widths w1 = 1 and w1 = 2 ----
            beams2 = []                                         # per w1: masked family scores
            for w1 in (1, 2):
                allowed = (parent1.view(1, -1, 1) == top1[:, :w1].unsqueeze(1)).any(2)   # [b, families]
                beams2.append(joint2.masked_fill(~allowed, NEG))
            # ---- gate 3, for every (w1, w2) ----
            beam_pred = torch.zeros(b, 2, 2, dtype=torch.long, device=device)
            m2 = torch.zeros(b, 2, device=device, dtype=torch.float64)
            for i, masked2 in enumerate(beams2):
                m2[:, i], _ = gap(masked2)
                top2 = top_two(masked2)
                for j, w2 in enumerate((1, 2)):
                    allowed = (parent2.view(1, -1, 1) == top2[:, :w2].unsqueeze(1)).any(2)
                    beam_pred[:, i, j] = joint3.masked_fill(~allowed, NEG).argmax(1)
            # ---- hard path: the gates' own decisions and confidences ----
            h1 = g1
            fam_allowed = parent1.unsqueeze(0) == h1.unsqueeze(1)
            fam_scores = cond[1].masked_fill(~fam_allowed, NEG)
            gm2, h2 = gap(fam_scores)
            sp_allowed = parent2.unsqueeze(0) == h2.unsqueeze(1)
            sp_scores = cond[2].masked_fill(~sp_allowed, NEG)
            gm3, h3 = gap(sp_scores)
            # A node with a single child has no runner-up: its margin is infinite.
            gate_margin = torch.stack([m1, gm2, gm3], dim=1).nan_to_num(posinf=1e4).clamp_max(1e4)
            gate_prob = torch.stack([cond[0].gather(1, h1[:, None])[:, 0], cond[1].gather(1, h2[:, None])[:, 0],
                                     cond[2].gather(1, h3[:, None])[:, 0]], dim=1).exp()

            cpu = lambda t: t.cpu().numpy()
            out["truth"][rows] = cpu(data.labels[index])
            out["specimen"][rows] = cpu(data.read_specimen[index])
            out["hard"][rows] = cpu(torch.stack([h1, h2, h3], dim=1))
            out["soft"][rows] = cpu(soft_pred)
            out["beam"][rows] = cpu(beam_pred)
            out["gate_prob"][rows] = cpu(gate_prob)
            out["gate_margin"][rows] = cpu(gate_margin)
            out["tied"][rows] = cpu(gate_margin == 0)
            out["m1"][rows] = cpu(m1.clamp_max(1e4))
            out["m2"][rows] = cpu(m2.nan_to_num(posinf=1e4).clamp_max(1e4))
            out["soft_logp"][rows] = cpu(joint3.max(1).values)
            out["soft_margin"][rows] = cpu(soft_gap.clamp_max(1e4))

    # Hard gating and the (1, 1) beam are the same rule. With the output
    # layers evaluated on integer codes and one tie rule throughout, they must
    # agree on every read whose candidates share a parent; they can differ only
    # where a tie spans two parents, which the check below bounds.
    differ = out["hard"][:, 2] != out["beam"][:, 0, 0]
    tied = out["tied"].any(axis=1)
    agree = float(1 - differ.mean())
    untied_disagreement = float((differ & ~tied).mean())
    assert untied_disagreement < 1e-4, f"hard gating and the width-1 beam disagree without a tie ({untied_disagreement:.6f})"
    out["beam"][:, 0, 0] = out["hard"][:, 2]
    leaf_truth = out["truth"][:, 2]
    summary = {"checkpoint": args.checkpoint, "bits": train_args["bits"], "fold": train_args["fold"],
               "seed": train_args["seed"], "levels": data.levels, "reads": n,
               "classifiers": sum(m is not None for m in models.values()),
               "hard_beam_agreement": agree,
               "tied_gates": [float(out["tied"][:, d].mean()) for d in range(3)],
               "reads_with_a_tied_gate": float(tied.mean()),
               "seconds": time.time() - started,
               "per_read": {"hard": float((out["hard"][:, 2] == leaf_truth).mean()),
                            "soft": float((out["soft"] == leaf_truth).mean()),
                            "beam_2_1": float((out["beam"][:, 1, 0] == leaf_truth).mean()),
                            "beam_1_2": float((out["beam"][:, 0, 1] == leaf_truth).mean()),
                            "beam_2_2": float((out["beam"][:, 1, 1] == leaf_truth).mean())}}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, meta=json.dumps(summary), names=json.dumps(data.names), **out)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
