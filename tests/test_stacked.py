#!/usr/bin/env python3
"""
The stacked trainer must compute, node for node, what an ordinary network
computes. Trains the full tree for a few steps at three bit widths and checks
that every unstacked network reproduces the stack's outputs.

Runs on the CPU so that it can be used while the GPU is busy:
    python tests/test_stacked.py
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from stacked import train_stacked          # noqa: E402
from train_tree import build_specs         # noqa: E402
from tree import Dataset                   # noqa: E402


def main():
    device = torch.device("cpu")
    data = Dataset("data/encoded", "data/manifests/genome_manifest.csv", ["gtype", "family", "species"], device)
    train_index = torch.nonzero(data.fold >= 2).flatten()
    val_index = torch.nonzero(data.fold == 1).flatten()
    specs, _ = build_specs(data, train_index, val_index)
    for bits in (32, 4, 1):
        args = argparse.Namespace(hidden=[1024, 128], bits=bits, lr=2e-3, steps=12, batch_size=64,
                                  eval_every=6, val_reads=256)
        models, val_acc, (stack, val_idx, _) = train_stacked(
            data, [s[1] for s in specs], [s[2] for s in specs], args, seed=0, log=lambda line: None)
        with torch.no_grad():
            x = data.unpack(val_idx.reshape(-1)).view(len(specs), val_idx.shape[1], -1)
            stacked_logits = stack(x)
            worst = 0.0
            for n, model in enumerate(models):
                own = model(x[n])
                reference = stacked_logits[n, :, :own.shape[1]]
                worst = max(worst, (own - reference).abs().max().item())
                assert torch.isinf(stacked_logits[n, :, own.shape[1]:]).all(), "padding classes must be masked"
        print(f"{bits:>2} bit: {len(models)} nodes, largest logit difference {worst:.2e}, "
              f"mean validation accuracy after 12 steps {sum(val_acc) / len(val_acc):.3f}")
        assert worst < 1e-3, "an unstacked network differs from the stack"
    print("stacked trainer matches per-node networks")


if __name__ == "__main__":
    main()
