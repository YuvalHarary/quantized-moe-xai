#!/usr/bin/env python3
"""
Post-training quantization of a trained 32-bit tree.

Every result of this work quantizes by training (learned step sizes at 8, 4
and 2 bit). Earlier studies of explanations under quantization quantize after
training. This script does that to a 32-bit checkpoint, so that the two can be
compared on the same networks: the weights of every network are kept, and only
the step sizes of the quantizers are chosen, without any gradient step.

Per network, layer by layer, with the layers before already quantized:
  weights      the step that minimizes the squared error between the weights
               and their b-bit codes, searched over a grid;
  activations  the same for the rectified, normalized activations of 8192
               training reads of the node.
Batch normalization keeps the statistics of the trained network. The result is
an ordinary checkpoint at b bit that every other script loads.

    python src/ptq.py --checkpoint checkpoints/gtype-family-species_b32_f0_s0_h64x32.pt --bits 8 --tag _h64x32ptq
"""

import argparse
import os

import torch
import torch.nn.functional as F

from quant import QMLP
from train_tree import build_specs
from tree import Dataset


def best_step(values, qn, qp, candidates=80):
    """Step s minimizing the squared error of round(clamp(v / s, qn, qp)) * s."""
    top = float(values.abs().max())
    if top == 0:
        return 1e-6
    reach = max(qp, -qn)
    best, best_error = None, float("inf")
    for fraction in torch.linspace(0.05, 1.0, candidates):
        step = float(fraction) * top / reach
        error = float(((values / step).clamp(qn, qp).round() * step - values).pow(2).mean())
        if error < best_error:
            best, best_error = step, error
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", required=True, help="a 32-bit tree")
    parser.add_argument("--bits", type=int, required=True, choices=[8, 4, 2])
    parser.add_argument("--tag", required=True, help="suffix of the new checkpoint, replacing the tree's own tag")
    parser.add_argument("--encoded_dir", default="data/encoded")
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--calibration_reads", type=int, default=8192)
    parser.add_argument("--out_dir", default="checkpoints")
    args = parser.parse_args()

    device = torch.device("cuda")
    saved = torch.load(args.checkpoint, map_location=device, weights_only=False)
    train_args = dict(saved["args"])
    assert train_args["bits"] == 32, "post-training quantization starts from a 32-bit tree"
    data = Dataset(args.encoded_dir, args.genome_manifest, train_args["levels"], device)
    fold = train_args["fold"]
    is_test, is_val = data.fold == fold, data.fold == (fold + 1) % 5
    specs, _ = build_specs(data, torch.nonzero(~is_test & ~is_val).flatten(), torch.nonzero(is_val).flatten())
    generator = torch.Generator(device=device).manual_seed(0)

    models = {}
    for (depth, parent), (read_index, _, classes), _ in specs:
        key = f"{depth}:{parent}"
        source = saved["models"][key]
        model = QMLP(1024, train_args["hidden"], classes, args.bits).to(device).eval()
        state = model.state_dict()
        for name, value in source.items():                         # weights, normalization, output scale
            state[name] = value.clone()
        model.load_state_dict(state)
        pick = read_index[torch.randint(len(read_index), (min(args.calibration_reads, len(read_index)),),
                                        device=device, generator=generator)]
        with torch.no_grad():
            x = data.unpack(pick)
            layers = list(model.hidden)
            for i in range(0, len(layers), 3):                      # linear, normalization, activation
                linear, norm, activation = layers[i:i + 3]
                q = linear.quantizer
                q.step.fill_(best_step(linear.weight, q.qn, q.qp))
                q.initialised.fill_(True)
                linear._cache = None
                rectified = F.relu(norm(linear(x)))
                q = activation.quantizer
                q.step.fill_(best_step(rectified, q.qn, q.qp))
                q.initialised.fill_(True)
                x = activation(norm(linear(x)))
            q = model.out.quantizer
            q.step.fill_(best_step(model.out.weight, q.qn, q.qp))
            q.initialised.fill_(True)
            model.out._cache = None
        models[key] = model.state_dict()

    train_args.update(bits=args.bits, tag=args.tag, quantized_after_training_from=args.checkpoint)
    name = f"{'-'.join(train_args['levels'])}_b{args.bits}_f{fold}_s{train_args['seed']}{args.tag}.pt"
    os.makedirs(args.out_dir, exist_ok=True)
    torch.save({"args": train_args, "names": saved["names"], "models": models}, os.path.join(args.out_dir, name))
    print("wrote", os.path.join(args.out_dir, name))


if __name__ == "__main__":
    main()
