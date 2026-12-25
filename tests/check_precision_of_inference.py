#!/usr/bin/env python3
"""
How often does a trained network's decision depend on floating-point rounding?
Evaluates the same classifiers in single and in double precision on held-out
reads and counts the reads whose prediction changes. A quantized network
emulated in floating point can place an activation within rounding error of a
quantization boundary; an integer implementation would have no such ambiguity.

    python tests/check_precision_of_inference.py checkpoints/<name>.pt [...]
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from explain import load_tree              # noqa: E402
from tree import Dataset                   # noqa: E402


def main():
    device = torch.device("cpu")
    data = None
    for path in sys.argv[1:]:
        args = torch.load(path, map_location="cpu", weights_only=False)["args"]
        if data is None:
            data = Dataset("data/encoded", "data/manifests/genome_manifest.csv", args["levels"], device)
        models, _ = load_tree(path, data, device)
        test = torch.nonzero(data.fold == args["fold"]).flatten()
        pick = test[torch.randperm(len(test), generator=torch.Generator().manual_seed(0))[:20000]]
        x = data.unpack(pick)
        changed, worst, count = 0, 0.0, 0
        with torch.no_grad():
            for key, model in models.items():
                if model is None:
                    continue
                single = model.float()(x)
                double = model.double()(x.double())
                flips = (single.argmax(1) != double.argmax(1)).float().mean().item()
                changed += flips
                worst = max(worst, flips)
                count += 1
                model.float()
        print(f"{os.path.basename(path)}: {args['bits']:>2} bit, {count} classifiers, 20000 reads each: "
              f"predictions changed by number format, mean {100 * changed / count:.4f}%, worst classifier {100 * worst:.4f}%")


if __name__ == "__main__":
    main()
