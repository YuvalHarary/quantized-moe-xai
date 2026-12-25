#!/usr/bin/env python3
"""
Integer-only form of a trained tree: is it the same classifier, and what does
one read cost?

A quantized network trained in floating point is a function of integers: its
weights are integer codes times a step size, and so are its activations. This
script removes the floating point. For every neuron it folds the weight step,
batch normalization and the activation step into integer constants, so that a
processor without floating point computes with integer sums, one multiply, one
shift and a clip (2 to 8 bit), or one comparison (1 bit):

  2 to 8 bit   code = clip((S * M + C) >> shift, 0, 2^b - 1)
  1 bit        activation = +1 if S >= T (or S <= T when the neuron's
               normalization gain is negative), else -1

where S is the integer sum of the neuron. It then runs this integer network on
held-out reads and reports

  agreement    with the floating-point reference, read for read
  operations   per read, counted exactly for each read from its own present
               5-mers and its own path through the tree
  memory       of the weights and of the per-neuron constants

Nothing is simulated on a chip: the operation counts are what any
implementation of this arithmetic must execute, and src/energy_model.py turns
them into cycles and energy for the target core.

    python src/integer_reference.py --checkpoint checkpoints/<name>.pt --out results/integer/<name>.json
"""

import argparse
import os
import json

import numpy as np
import torch
import torch.nn.functional as F

from explain import load_tree              # noqa: E402
from tree import Dataset                   # noqa: E402

EPS = 1e-5


def codes_of(layer):
    """Integer weight codes of a QLinear, as int64 [out, in]."""
    if layer.bits == 1:
        return torch.where(layer.weight.detach() > 0, 1, -1).long().cpu().numpy(), 1.0
    q = layer.quantizer
    step = float(q.step.detach().clamp_min(1e-8))
    return q.codes(layer.weight.detach()).long().cpu().numpy(), step


def fold(norm, unit, act_step, qp, s_bound, bits):
    """Integer constants of one layer's neurons. `unit` is the real value of
    one unit of the integer sum S."""
    gamma = norm.weight.detach().double().cpu().numpy()
    beta = norm.bias.detach().double().cpu().numpy()
    mean = norm.running_mean.detach().double().cpu().numpy()
    gain = gamma / np.sqrt(norm.running_var.detach().double().cpu().numpy() + EPS)
    if bits == 1:
        # +1 iff (S*unit - mean)*gain + beta > 0
        threshold = np.zeros(len(gain), dtype=np.int64)
        flip = np.zeros(len(gain), dtype=np.int64)
        for i, g in enumerate(gain):
            if g == 0:
                threshold[i] = -2 ** 30 if beta[i] > 0 else 2 ** 30
                continue
            theta = (mean[i] - beta[i] / g) / unit
            if g > 0:
                threshold[i] = int(np.floor(theta)) + 1          # S >= T
            else:
                threshold[i] = int(np.ceil(theta)) - 1           # S <= T
                flip[i] = 1
        return {"T": np.clip(threshold, -2 ** 30, 2 ** 30), "flip": flip}
    slope = unit * gain / act_step                               # code = round(S*slope + offset)
    offset = (beta - mean * gain) / act_step
    reach = s_bound * np.abs(slope)                              # largest |S*slope| of each neuron
    shift = int(np.clip(np.floor(np.log2(2.0 ** 30 / max(reach.max(), qp + 2.0))), 6, 24))
    m = np.round(slope * 2.0 ** shift).astype(np.int64)
    c = np.round(offset * 2.0 ** shift).astype(np.int64) + (1 << (shift - 1))
    # A neuron whose offset dwarfs its reach is constant; pin it so that C cannot overflow.
    constant = np.abs(offset) > reach + qp + 2
    m[constant] = 0
    c[constant] = np.where(offset[constant] > 0, (qp << shift) + (1 << (shift - 1)), 0)
    assert np.abs(c).max() < 2 ** 31 and (np.abs(m) * s_bound).max() < 2 ** 31, "32-bit overflow"
    return {"M": m, "C": c, "shift": shift}


def integer_node(model, bits):
    """Integer constants and weight codes of one network."""
    layers = [m for m in model.hidden if hasattr(m, "bits") and hasattr(m, "weight")]
    norms = [m for m in model.hidden if isinstance(m, torch.nn.BatchNorm1d)]
    acts = [m for m in model.hidden if not hasattr(m, "weight")]
    qp = 1 if bits == 1 else 2 ** bits - 1
    out, previous_step, previous_max = [], 1.0, 1              # the input is +1/-1
    for layer, norm, act in zip(layers, norms, acts):
        codes, w_step = codes_of(layer)
        act_step = 1.0 if bits == 1 else float(act.quantizer.step.detach().clamp_min(1e-8))
        s_bound = float(np.abs(codes).sum(1).max()) * previous_max
        out.append({"codes": codes, **fold(norm, w_step * previous_step, act_step, qp, s_bound, bits)})
        previous_step, previous_max = act_step, qp
    codes, _ = codes_of(model.out)
    return {"hidden": out, "out": codes, "qp": qp}


def run_node(node, x, bits):
    """Integer forward pass. x: [n, in] of +1/-1 (int64). Returns integer scores."""
    a = x
    for layer in node["hidden"]:
        s = a @ layer["codes"].T                                # integer sums
        if bits == 1:
            on = np.where(layer["flip"] == 1, s <= layer["T"], s >= layer["T"])
            a = np.where(on, 1, -1).astype(np.int64)
        else:
            a = np.clip((s * layer["M"] + layer["C"]) >> layer["shift"], 0, node["qp"])
    return a @ node["out"].T


def node_operations(node, bits, present):
    """Operations of one network for a read with `present` 5-mers set.
    first_add   weight additions of the first layer, one per (present 5-mer,
                neuron): the layer sums the weight columns of the present 5-mers
    first_word  at 1 bit, 32-bit XNOR-and-count operations of the first layer
    mac         byte multiply-accumulates of the later layers
    word        32-bit XNOR-and-count operations of the later layers at 1 bit
    neuron      per-neuron requantizations or threshold comparisons
    """
    ops = {"first_add": 0, "first_word": 0, "mac": 0, "word": 0, "neuron": 0, "class": node["out"].shape[0]}
    shapes = [layer["codes"].shape for layer in node["hidden"]] + [node["out"].shape]
    for index, (n_out, n_in) in enumerate(shapes):
        if index == 0:
            if bits == 1:
                ops["first_word"] += n_out * ((n_in + 31) // 32)
            else:
                ops["first_add"] += n_out * present
        elif bits == 1:
            ops["word"] += n_out * ((n_in + 31) // 32)
        else:
            ops["mac"] += n_out * n_in
        if index < len(shapes) - 1:
            ops["neuron"] += n_out
    return ops


def node_memory_bits(node, bits):
    """Weights at their bit width, plus the per-neuron constants (two 32-bit
    words per neuron at 2 to 8 bit, one 16-bit threshold and a flag at 1 bit)."""
    weights = sum(layer["codes"].size for layer in node["hidden"]) + node["out"].size
    neurons = sum(layer["codes"].shape[0] for layer in node["hidden"])
    return weights * bits, neurons * (17 if bits == 1 else 64)


@torch.no_grad()
def reference(data, models, x):
    """Hard-gated predictions of the floating-point reference with exact
    integer output scores and ties to the lowest class."""
    n = x.shape[0]
    pred = torch.zeros(n, 3, dtype=torch.long)
    parent = torch.full((n,), -1, dtype=torch.long)
    for depth in range(3):
        width = len(data.names[data.levels[depth]])
        logit = torch.full((n, width), float("-inf"), dtype=torch.float64)
        for value in parent.unique().tolist():
            rows = torch.nonzero(parent == value).flatten()
            children = (torch.arange(width) if depth == 0 else torch.nonzero(data.parent[depth] == value).flatten())
            model = models[(depth, value)]
            logit[rows[:, None], children[None, :]] = 0.0 if model is None else model.exact_logits(x[rows])
        pred[:, depth] = logit.argmax(1)
        parent = pred[:, depth]
    return pred


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--encoded_dir", default="data/encoded")
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--test_reads", type=int, default=20000)
    args = parser.parse_args()

    train_args = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["args"]
    bits = train_args["bits"]
    assert bits in (1, 2, 4, 8), "only integer networks have an integer form"
    data = Dataset(args.encoded_dir, args.genome_manifest, train_args["levels"], torch.device("cpu"))
    models, _ = load_tree(args.checkpoint, data, torch.device("cpu"))
    trunk = train_args.get("trunk", 0)
    integer = {key: (None if model is None else integer_node(model, bits)) for key, model in models.items()}

    test = torch.nonzero(data.fold == train_args["fold"]).flatten()
    pick = test[torch.randperm(len(test), generator=torch.Generator().manual_seed(0))[:args.test_reads]]
    pick = torch.sort(pick).values
    x_float = data.unpack(pick)
    x = x_float.numpy().astype(np.int64)
    present = (x > 0).sum(1)
    truth = data.labels[pick].numpy()
    ref = reference(data, models, x_float).numpy()

    # Integer inference with hard gating, and the operations of each read.
    n = len(pick)
    pred = np.zeros((n, 3), dtype=np.int64)
    parent = np.full(n, -1, dtype=np.int64)
    totals = {key: np.zeros(n) for key in ("first_add", "first_word", "mac", "word", "neuron", "class")}
    for depth in range(3):
        width = len(data.names[data.levels[depth]])
        for value in np.unique(parent):
            rows = np.nonzero(parent == value)[0]
            children = (np.arange(width) if depth == 0
                        else torch.nonzero(data.parent[depth] == int(value)).flatten().numpy())
            node = integer[(depth, int(value))]
            if node is None:
                pred[rows, depth] = children[0]
                continue
            scores = run_node(node, x[rows], bits)
            pred[rows, depth] = children[scores.argmax(1)]        # ties to the lowest class
            fixed = node_operations(node, bits, 0)
            per_kmer = node["hidden"][0]["codes"].shape[0] if node["hidden"] else node["out"].shape[0]
            for key, count in fixed.items():
                # A shared first layer is computed once per read, at the root.
                if trunk and depth > 0 and key == "first_word":
                    continue
                if trunk and depth > 0 and key == "neuron":
                    count -= node["hidden"][0]["codes"].shape[0]
                totals[key][rows] += count
            if bits != 1 and not (trunk and depth > 0):
                totals["first_add"][rows] += per_kmer * present[rows]
        parent = pred[:, depth]

    weight_bits = const_bits = 0
    seen_trunk = False
    for node in integer.values():
        if node is None:
            continue
        w, c = node_memory_bits(node, bits)
        if trunk and seen_trunk:                                  # the shared first layer is stored once
            first = node["hidden"][0]["codes"]
            w -= first.size * bits
            c -= first.shape[0] * (17 if bits == 1 else 64)
        seen_trunk = True
        weight_bits, const_bits = weight_bits + w, const_bits + c

    result = {
        "checkpoint": args.checkpoint, "bits": bits, "hidden": train_args["hidden"], "trunk": trunk,
        "fold": train_args["fold"], "reads": n,
        "agreement_with_float": {data.levels[d]: float((pred[:, d] == ref[:, d]).mean()) for d in range(3)},
        "accuracy_integer": {data.levels[d]: float((pred[:, d] == truth[:, d]).mean()) for d in range(3)},
        "accuracy_float": {data.levels[d]: float((ref[:, d] == truth[:, d]).mean()) for d in range(3)},
        "present_kmers": {"mean": float(present.mean()), "min": int(present.min()), "max": int(present.max())},
        "operations_per_read": {key: {"mean": float(v.mean()), "max": float(v.max())} for key, v in totals.items()},
        "memory_kb": {"weights": weight_bits / 8e3, "neuron_constants": const_bits / 8e3,
                      "total": (weight_bits + const_bits) / 8e3},
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(result, handle, indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
