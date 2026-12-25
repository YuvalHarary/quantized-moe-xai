#!/usr/bin/env python3
"""
Are the differences between a stacked network and its unstacked copy rounding
artefacts? Trains the tree briefly at 2 and 4 bits, then compares the two in
single and in double precision. If the differences come from activations that
land within single-precision rounding error of a quantization boundary, they
should all but vanish in double precision.

    python tests/test_rounding.py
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
    data = Dataset("data/encoded", "data/manifests/genome_manifest.csv", ["gtype", "family", "species"],
                   torch.device("cpu"))
    specs, _ = build_specs(data, torch.nonzero(data.fold >= 2).flatten(), torch.nonzero(data.fold == 1).flatten())
    for bits in (2, 4):
        args = argparse.Namespace(hidden=[1024, 128], bits=bits, lr=2e-3, steps=60, batch_size=256,
                                  eval_every=30, val_reads=2048)
        models, _, (stack, val_idx, _) = train_stacked(
            data, [s[1] for s in specs], [s[2] for s in specs], args, seed=0, log=lambda line: None)
        x = data.unpack(val_idx.reshape(-1)).view(len(specs), val_idx.shape[1], -1)
        for name, dtype in (("single", torch.float32), ("double", torch.float64)):
            stack_d = stack.to(dtype)
            with torch.no_grad():
                reference = stack_d(x.to(dtype))
                differ, flipped, total = 0, 0, 0
                for n, model in enumerate(models):
                    own = model.to(dtype)(x[n].to(dtype))
                    ref = reference[n, :, :own.shape[1]]
                    differ += ((own - ref).abs().amax(1) > 1e-5).sum().item()
                    flipped += (own.argmax(1) != ref.argmax(1)).sum().item()
                    total += own.shape[0]
            print(f"{bits} bit, {name} precision: {differ} of {total} reads differ in some logit "
                  f"({100 * differ / total:.3f}%), {flipped} change their prediction")
        stack.to(torch.float32)


if __name__ == "__main__":
    main()
