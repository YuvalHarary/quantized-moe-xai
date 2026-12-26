#!/usr/bin/env python3
"""
Forwarding curve of the edge node (Section 8.6 of the paper).

An edge node forwards the specimens whose vote margin is at most a threshold, and the threshold is a quantile of the
vote margins of the validation specimens. This script gives, for every target share from 0 to 10%, the share of the
test specimens that is forwarded and the accuracy on those that the node retains, as the mean over the five folds.

Two steps:

  margins   the vote margin and the correctness of every validation and test specimen, for the main model at 32, 4
            and 1 bit (from the per-read records of src/evaluate_tree.py) and for the best mixed tree within a memory
            budget (the networks named in results/compose/f*.csv, evaluated as in src/compose_tree.py: every fourth
            read of a specimen). Needs the GPU, the encoded reads and the checkpoints.
  curve     the curve from those margins. Needs only the file written by the first step.

    python src/forwarding_curve.py margins --out results/forwarding/specimens.csv
    python src/forwarding_curve.py curve --specimens results/forwarding/specimens.csv --out results/forwarding/curve.csv
"""

import argparse
import csv
import glob
import os
import re

import numpy as np


def write(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main_model(bits, fold, tag):
    from analyse_eval import load
    from thresholds_on_validation import vote_margin
    out = []
    for split, folder in (("val", f"results/eval_{tag}_val"), ("test", f"results/eval_{tag}")):
        margin, right = vote_margin(load(f"{folder}/b{bits}_f{fold}_s0.npz"))
        out += [{"model": f"main@{bits}", "fold": fold, "split": split, "margin": round(float(m), 6), "correct": int(r)}
                for m, r in zip(margin, right)]
    return out


def mixed_tree(fold, budget, data, args, device):
    """The best tree within the budget on the validation fold, evaluated as in src/compose_tree.py."""
    import torch
    from compose_budgets import best
    from explain import load_tree

    with open(os.path.join(args.compose, f"f{fold}.csv"), newline="") as handle:
        rows = list(csv.DictReader(handle))
    if args.composition:                              # one fixed composition on every fold, instead of the best per fold
        root, family, species = args.composition.split(",")
        pick = next(r for r in rows if (r["root"], r["family"], r["species"]) == (root, family, species))
    else:
        pick = best(rows, budget)
    nodes = data.nodes()
    widths = [len(data.names[level]) for level in data.levels]
    val_fold = (fold + 1) % 5
    reads = {"val": torch.nonzero(data.fold == val_fold).flatten()[::args.every],
             "test": torch.nonzero(data.fold == fold).flatten()[::args.every]}
    pattern = re.compile(rf"gtype-family-species_b(\d+)_f{fold}_s0(?:_h([0-9x]+|linear))?\.pt$")
    paths = sorted(p for p in glob.glob(os.path.join(args.checkpoints, "*.pt")) if pattern.search(p))

    def tree_of(name):
        hidden, bits = name.split("@")
        for path in paths:
            file_bits, suffix = pattern.search(path).groups()
            if file_bits != bits or (suffix is not None and suffix != hidden):
                continue
            models, saved = load_tree(path, data, device)
            if ("x".join(map(str, saved["hidden"])) if saved["hidden"] else "linear") == hidden and saved["bits"] == int(bits):
                return models
        raise FileNotFoundError(f"no checkpoint for {name} on fold {fold}")

    chosen = {split: None for split in reads}       # class chosen at the level above, per read
    with torch.no_grad():
        for depth, name in enumerate((pick["root"], pick["family"], pick["species"])):
            models = tree_of(name)
            for split, index in reads.items():
                pred = torch.zeros(len(index), 1 if depth == 0 else widths[depth - 1], dtype=torch.int16, device=device)
                for start in range(0, len(index), 65536):
                    rows = slice(start, start + 65536)
                    x = data.unpack(index[rows])
                    for d, parent, children in nodes:
                        if d != depth:
                            continue
                        model = models[(d, parent)]
                        local = model.exact_logits(x).argmax(1) if model is not None else \
                            torch.zeros(x.shape[0], dtype=torch.long, device=device)
                        pred[rows, max(parent, 0)] = children[local].to(torch.int16)
                above = chosen[split] if depth else torch.zeros(len(index), dtype=torch.long, device=device)
                chosen[split] = pred.gather(1, above[:, None])[:, 0].long()
            del models

    out = []
    n_specimens = len(data.specimens)
    spec_truth = data.spec_labels[:, 2]
    for split, split_fold in (("val", val_fold), ("test", fold)):
        members = torch.nonzero(data.spec_fold == split_fold).flatten()
        votes = torch.bincount(data.read_specimen[reads[split]] * widths[2] + chosen[split],
                               minlength=n_specimens * widths[2]).view(n_specimens, widths[2])[members]
        top = votes.topk(2, dim=1).values.double()
        margin = ((top[:, 0] - top[:, 1]) / votes.sum(1)).cpu().numpy()
        right = (votes.argmax(1) == spec_truth[members]).cpu().numpy()
        recorded = float(pick[f"{split}_specimen"])
        if args.every == 4:                           # the sampling of src/compose_tree.py, whose result is on record
            assert abs(right.mean() - recorded) < 1e-4, (fold, split, right.mean(), recorded)
        elif split == "test":
            measured = right.mean()
        out += [{"model": f"mixed{budget:g}kB", "fold": fold, "split": split, "margin": round(float(m), 6), "correct": int(r)}
                for m, r in zip(margin, right)]
    print(f"fold {fold}: {pick['root']} / {pick['family']} / {pick['species']}, {float(pick['storage_kb']):.0f} kB, "
          f"test specimens {100 * float(pick['test_specimen']):.2f}%" + ("" if args.every == 4 else f" (every {args.every}. read: {100 * measured:.2f}%)"), flush=True)
    return out


def margins(args):
    import torch
    from tree import Dataset
    rows = []
    for bits in ([] if args.skip_main else args.bits):
        for fold in range(5):
            rows += main_model(bits, fold, args.tag)
        print(f"main model, {bits} bit: done", flush=True)
    device = torch.device("cuda")
    data = Dataset(args.encoded_dir, args.genome_manifest, ["gtype", "family", "species"], device)
    for fold in range(5):
        rows += mixed_tree(fold, args.budget, data, args, device)
    write(args.out, rows)
    print(f"wrote {args.out}: {len(rows)} specimens")


def curve(args):
    with open(args.specimens, newline="") as handle:
        rows = list(csv.DictReader(handle))
    models = list(dict.fromkeys(r["model"] for r in rows))
    table = {}
    for r in rows:
        table.setdefault((r["model"], int(r["fold"]), r["split"]), []).append((float(r["margin"]), int(r["correct"])))
    targets = [round(0.0025 * i, 4) for i in range(41)]
    out = []
    for model in models:
        for q in targets:
            per_fold = []
            for fold in range(5):
                val = np.array(table[(model, fold, "val")])
                test = np.array(table[(model, fold, "test")])
                right = test[:, 1] > 0
                sent = test[:, 0] <= np.quantile(val[:, 0], q) if q > 0 else np.zeros(len(test), dtype=bool)
                per_fold.append((sent.mean(), right[~sent].mean(), (~right[sent]).sum() / max((~right).sum(), 1)))
            stats = np.array(per_fold) * 100
            out.append({"model": model, "target": q,
                        "forwarded": round(stats[:, 0].mean(), 3), "forwarded_sd": round(stats[:, 0].std(ddof=1), 3),
                        "accuracy_kept": round(stats[:, 1].mean(), 3), "accuracy_kept_sd": round(stats[:, 1].std(ddof=1), 3),
                        "errors_forwarded": round(stats[:, 2].mean(), 2)})
    write(args.out, out)
    for row in out:
        if row["target"] in (0.0, 0.02, 0.05, 0.1):
            print(f"{row['model']:12s} target {100 * row['target']:4.1f}%: forwarded {row['forwarded']:5.2f} ± {row['forwarded_sd']:.2f}%, "
                  f"correct among the retained {row['accuracy_kept']:.2f} ± {row['accuracy_kept_sd']:.2f}%, "
                  f"errors forwarded {row['errors_forwarded']:.0f}%")
    print(f"wrote {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="step", required=True)
    m = sub.add_parser("margins")
    m.add_argument("--bits", type=int, nargs="+", default=[32, 4, 1])
    m.add_argument("--tag", default="h64x32")
    m.add_argument("--budget", type=float, default=96, help="memory budget of the mixed tree, in kB")
    m.add_argument("--compose", default="results/compose")
    m.add_argument("--encoded_dir", default="data/encoded")
    m.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    m.add_argument("--checkpoints", default="checkpoints")
    m.add_argument("--every", type=int, default=4, help="use every n-th read of each specimen for the mixed tree")
    m.add_argument("--composition", default=None,
                   help="root,family,species of one mixed tree for every fold, for example 64x32@2,linear@4,linear@2")
    m.add_argument("--skip_main", action="store_true", help="only the mixed tree")
    m.add_argument("--out", default="results/forwarding/specimens.csv")
    m.set_defaults(run=margins)
    c = sub.add_parser("curve")
    c.add_argument("--specimens", default="results/forwarding/specimens.csv")
    c.add_argument("--out", default="results/forwarding/curve.csv")
    c.set_defaults(run=curve)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
