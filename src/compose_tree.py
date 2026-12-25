#!/usr/bin/env python3
"""
Trees assembled from separately trained networks: where should memory go?

Every network of a tree is trained on the reads that truly belong beneath its
node, independently of the networks above and below it. The root of one
trained tree can therefore be combined with the family networks of a second
and the species networks of a third, of any width and any precision, without
training anything: the combination is exactly the tree that training those
three choices together would have produced.

This script evaluates every such combination of the trees found in
checkpoints/ for one fold and seed. A variant is a (width, precision) pair; a
combination takes one variant for each of the three levels. For each it
reports the storage of the weights, the modelled cycles and energy per read
(src/energy_model.py), and accuracy per read and per specimen under hard
gating.

Combinations are compared on the validation fold and reported on the test
fold, so that the best combination of thousands is not chosen on the reads it
is scored on. A combination is on the frontier when no other combination has
both less storage and higher validation accuracy per specimen.

    python src/compose_tree.py --fold 0 --out results/compose/f0.csv
"""

import argparse
import csv
import glob
import itertools
import os
import re

import torch

from energy_model import CLOCK_HZ, COST, PJ_PER_CYCLE, cycles_of, network_operations
from explain import load_tree
from quant import weight_bits
from tree import Dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--encoded_dir", default="data/encoded")
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--checkpoints", default="checkpoints")
    parser.add_argument("--every", type=int, default=4, help="use every n-th read of each specimen")
    parser.add_argument("--out", default="results/compose/f0.csv")
    args = parser.parse_args()
    device = torch.device("cuda")

    # Plain trees only: a network that shares its first layer cannot be moved alone.
    pattern = re.compile(rf"gtype-family-species_b(\d+)_f{args.fold}_s{args.seed}(_h[0-9x]+|_hlinear)?\.pt$")
    found = sorted(p for p in glob.glob(os.path.join(args.checkpoints, "*.pt")) if pattern.search(p))
    data = Dataset(args.encoded_dir, args.genome_manifest, ["gtype", "family", "species"], device)
    nodes = data.nodes()
    widths = [len(data.names[level]) for level in data.levels]
    val_fold = (args.fold + 1) % 5
    reads = {}
    for name, fold in (("val", val_fold), ("test", args.fold)):
        index = torch.nonzero(data.fold == fold).flatten()
        reads[name] = index[::args.every]
    n_specimens = len(data.specimens)

    variants = []
    for path in found:
        models, saved = load_tree(path, data, device)
        hidden, bits = list(saved["hidden"]), saved["bits"]
        variant = {"name": ("x".join(map(str, hidden)) if hidden else "linear") + f"@{bits}", "hidden": hidden,
                   "bits": bits, "storage": [0.0, 0.0, 0.0], "pred": {}}
        for depth, parent, children in nodes:
            if models[(depth, parent)] is not None:
                variant["storage"][depth] += weight_bits(models[(depth, parent)]) / 8e3      # kilobytes
        engine_bits = min(bits, 8)
        # Classes decided by the network a read meets at each level, averaged over reads.
        variant["cycles"] = [cycles_of(network_operations(hidden, classes, engine_bits), engine_bits) - COST["encode"]
                             for classes in (5, 5.6, 10.6)]
        with torch.no_grad():
            for split, index in reads.items():
                # pred[depth][read, parent] = class chosen at this depth if the level above chose `parent`
                pred = [torch.zeros(len(index), 1, dtype=torch.int16, device=device),
                        torch.zeros(len(index), widths[0], dtype=torch.int16, device=device),
                        torch.zeros(len(index), widths[1], dtype=torch.int16, device=device)]
                for start in range(0, len(index), 65536):
                    rows = slice(start, start + 65536)
                    x = data.unpack(index[rows])
                    for depth, parent, children in nodes:
                        model = models[(depth, parent)]
                        local = model.exact_logits(x).argmax(1) if model is not None else \
                            torch.zeros(x.shape[0], dtype=torch.long, device=device)
                        pred[depth][rows, max(parent, 0)] = children[local].to(torch.int16)
                variant["pred"][split] = pred
        variants.append(variant)
        print(f"{variant['name']}: storage {[round(v) for v in variant['storage']]} kB by level", flush=True)

    truth = {split: data.labels[index, 2] for split, index in reads.items()}
    specimen = {split: data.read_specimen[index] for split, index in reads.items()}
    spec_truth = data.spec_labels[:, 2]
    in_split = {"val": torch.nonzero(data.spec_fold == val_fold).flatten(),
                "test": torch.nonzero(data.spec_fold == args.fold).flatten()}

    rows = []
    with torch.no_grad():
        for root, family, species in itertools.product(range(len(variants)), repeat=3):
            row = {"root": variants[root]["name"], "family": variants[family]["name"],
                   "species": variants[species]["name"],
                   "storage_kb": variants[root]["storage"][0] + variants[family]["storage"][1]
                   + variants[species]["storage"][2]}
            cycles = COST["encode"] + variants[root]["cycles"][0] + variants[family]["cycles"][1] \
                + variants[species]["cycles"][2]
            row["cycles"] = round(cycles)
            row["microjoule"] = cycles * PJ_PER_CYCLE * 1e-6
            row["reads_per_second"] = CLOCK_HZ / cycles
            for split in ("val", "test"):
                g = variants[root]["pred"][split][0][:, 0].long()
                f = variants[family]["pred"][split][1].gather(1, g[:, None])[:, 0].long()
                s = variants[species]["pred"][split][2].gather(1, f[:, None])[:, 0].long()
                votes = torch.bincount(specimen[split] * widths[2] + s, minlength=n_specimens * widths[2])
                called = votes.view(n_specimens, widths[2])[in_split[split]].argmax(1)
                row[f"{split}_read"] = float((s == truth[split]).float().mean())
                row[f"{split}_specimen"] = float((called == spec_truth[in_split[split]]).float().mean())
            rows.append(row)

    # Frontier on the validation fold: less storage or better accuracy than every other combination.
    rows.sort(key=lambda r: (r["storage_kb"], -r["val_specimen"]))
    best = -1.0
    for row in rows:
        row["frontier"] = int(row["val_specimen"] > best)
        best = max(best, row["val_specimen"])
    for row in rows:
        row["uniform"] = int(row["root"] == row["family"] == row["species"])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()})
    print(f"{len(variants)} variants, {len(rows)} combinations, {sum(r['frontier'] for r in rows)} on the frontier")
    for row in rows:
        if row["frontier"]:
            print(f"{row['storage_kb']:9.1f} kB  {row['microjoule']:6.2f} uJ  root {row['root']:12s} family {row['family']:12s} "
                  f"species {row['species']:12s} specimen {row['test_specimen']:.4f} read {row['test_read']:.4f}")


if __name__ == "__main__":
    main()
