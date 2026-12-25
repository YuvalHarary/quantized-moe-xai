#!/usr/bin/env python3
"""
Which networks of a tree does the positive bound on the quantizer step change?

A network is saved at its best validation step, so a step that turned
non-positive late in training leaves a healthy saved network behind and cannot
be found by scanning checkpoints, although the bound gives that network more
useful training and may change it. This trains one stacked tree twice on the
same GPU, without the bound (as before the repair) and with it, records at
every update which networks hold a non-positive step, and compares the best
validation accuracy of every network. Only networks whose step was
non-positive at some update of the unbounded training may differ.

With --once the tree is trained once, with the bound, and the networks whose
step reached the bound are listed. If none did, the bound changed no number
of the training, and a tree trained before the repair stands as it is.

    python tests/diagnose_step.py --bits 8 --fold 3 --hidden 64 32
    python tests/diagnose_step.py --bits 4 --fold 0 --hidden 64 32 --tag _h64x32 --once
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import stacked                             # noqa: E402
from train_tree import build_specs         # noqa: E402
from tree import Dataset                   # noqa: E402

FLOOR = stacked.STEP_FLOOR


def train(data, specs, args, seed, bounded):
    """Returns (best validation accuracy per node, {node: first update at which a step was at or
    below the bound}, smallest step seen at any update)."""
    stacked.STEP_FLOOR = FLOOR if bounded else float("-inf")
    first_bad, update, lowest = {}, [0], [float("inf")]
    original = stacked.StackedQMLP.clamp_latent_weights

    def recording(self):
        original(self)
        update[0] += 1
        steps = torch.stack([s.detach().view(-1) for s in list(self.w_step) + list(self.a_step)])
        lowest[0] = min(lowest[0], steps.min().item())
        for n in torch.nonzero((steps <= FLOOR).any(0)).flatten().tolist():
            first_bad.setdefault(n, update[0])

    stacked.StackedQMLP.clamp_latent_weights = recording
    try:
        _, accs, _ = stacked.train_stacked(data, [s[1] for s in specs], [s[2] for s in specs], args, seed=seed,
                                           log=lambda line: None)
    finally:
        stacked.StackedQMLP.clamp_latent_weights = original
        stacked.STEP_FLOOR = FLOOR
    return accs, first_bad, lowest[0]


def recorded(path):
    return [node["val_accuracy"] for node in json.load(open(path))["nodes"]] if os.path.exists(path) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--bits", type=int, default=8)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden", type=int, nargs="+", default=[1024, 128])
    parser.add_argument("--steps", type=int, default=9000)
    parser.add_argument("--tag", default="", help="tag of the recorded runs to compare with, e.g. _h64x32")
    parser.add_argument("--encoded_dir", default="data/encoded")
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--runs_dir", default="results/runs", help="where the recorded run of this tree is")
    parser.add_argument("--once", action="store_true", help="train once, with the bound, and list the networks that reached it")
    cli = parser.parse_args()
    cli.hidden = [width for width in cli.hidden if width > 0]       # "--hidden 0": a linear classifier
    args = argparse.Namespace(hidden=cli.hidden, bits=cli.bits, lr=2e-3, steps=cli.steps, batch_size=4096,
                              eval_every=1000, val_reads=100000, trunk=0)
    device = torch.device("cuda")
    data = Dataset(cli.encoded_dir, cli.genome_manifest, ["gtype", "family", "species"], device)
    is_test, is_val = data.fold == cli.fold, data.fold == (cli.fold + 1) % 5
    specs, _ = build_specs(data, torch.nonzero(~is_test & ~is_val).flatten(), torch.nonzero(is_val).flatten())
    names = [data.node_name(*spec[0]) for spec in specs]

    label = f"b{cli.bits}_f{cli.fold}_s{cli.seed}{cli.tag}"
    run = f"gtype-family-species_{label}.json"
    if cli.once:
        bound, at_bound, lowest = train(data, specs, args, 1000 * cli.seed, bounded=True)
        saved = recorded(os.path.join(cli.runs_dir, run))
        same = "no recorded run" if saved is None else \
            f"{sum(a == b for a, b in zip(bound, saved))} of {len(saved)} networks of the recorded run reproduced exactly"
        print(f"{label} on {torch.cuda.get_device_name(0)}: smallest step at any update {lowest:.2e}; reached the bound: "
              + (", ".join(f"{names[n]} (from update {at_bound[n]})" for n in sorted(at_bound)) or "none") + f"; {same}", flush=True)
        return
    free, free_bad, _ = train(data, specs, args, 1000 * cli.seed, bounded=False)
    bound, bound_bad, _ = train(data, specs, args, 1000 * cli.seed, bounded=True)
    changed = [n for n in range(len(specs)) if free[n] != bound[n]]
    print(f"{label} on {torch.cuda.get_device_name(0)}")
    print("  step non-positive at some update, without the bound: "
          + (", ".join(f"{names[n]} (from update {free_bad[n]})" for n in sorted(free_bad)) or "none"))
    print("  validation accuracy differs with the bound:          "
          + (", ".join(f"{names[n]} {free[n]:.3f} -> {bound[n]:.3f}" for n in changed) or "none"))
    print(f"  networks that differ without ever having had such a step: {len(set(changed) - set(free_bad))}; "
          f"non-positive steps with the bound: {len(bound_bad)}")
    for what, accs, path in (("before the repair", free, os.path.join("results/stepbug/runs", run)),
                             ("after the repair", bound, os.path.join(cli.runs_dir, run))):
        saved = recorded(path)
        if saved is not None:
            same = sum(a == b for a, b in zip(accs, saved))
            print(f"  the recorded run {what} ({path}): {same} of {len(saved)} networks reproduced exactly")


if __name__ == "__main__":
    main()
