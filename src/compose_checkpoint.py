#!/usr/bin/env python3
"""
Write a tree whose three levels come from different trained trees.

The networks of a tree are trained independently, each on the reads that truly
belong beneath its node, so taking the root of one checkpoint, the family
networks of another and the species networks of a third gives a valid tree
without training (src/compose_tree.py finds which combinations are worth
taking). The result is an ordinary checkpoint that every other script loads;
it records the width and precision of each network under "node_args".

    python src/compose_checkpoint.py --root A.pt --family B.pt --species C.pt --tag _c192
"""

import argparse
import os

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", required=True)
    parser.add_argument("--family", required=True)
    parser.add_argument("--species", required=True)
    parser.add_argument("--tag", required=True, help="suffix of the new checkpoint's name, for example _c192")
    parser.add_argument("--out_dir", default="checkpoints")
    args = parser.parse_args()

    parts = [torch.load(path, map_location="cpu", weights_only=False) for path in (args.root, args.family, args.species)]
    first = parts[0]
    for part in parts[1:]:
        assert part["names"] == first["names"], "the trees do not share their classes"
        assert (part["args"]["fold"], part["args"]["levels"]) == (first["args"]["fold"], first["args"]["levels"]), \
            "the trees were not trained on the same fold and levels"
    models, node_args = {}, {}
    for depth, part in enumerate(parts):
        assert not part["args"].get("trunk"), "a network that shares its first layer cannot be moved alone"
        for key, state in part["models"].items():
            if key.split(":")[0] == str(depth):
                models[key] = state
                node_args[key] = {"hidden": part["args"]["hidden"], "bits": part["args"]["bits"]}
    out_args = dict(first["args"])
    out_args["composed_from"] = [args.root, args.family, args.species]
    name = f"gtype-family-species_b{first['args']['bits']}_f{first['args']['fold']}_s{first['args']['seed']}{args.tag}.pt"
    path = os.path.join(args.out_dir, name)
    torch.save({"args": out_args, "names": first["names"], "models": models, "node_args": node_args}, path)
    bits = sum(sum(v.numel() for k, v in state.items() if k.endswith("weight") and v.dim() == 2) * node_args[key]["bits"]
               for key, state in models.items())
    print(f"wrote {path}: {len(models)} networks, about {bits / 8e3:.0f} kB of weights")


if __name__ == "__main__":
    main()
