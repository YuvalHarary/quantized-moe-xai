#!/usr/bin/env python3
"""
What the positive bound on the quantizer step changed (scripts/l40_step_fix.sbatch).

For every retrained 8-bit tree, compares it with the tree set aside in
results/stepbug and checkpoints/stepbug: which networks had a step that was
not positive, which networks' validation accuracy changed, and the accuracy
of the tree before and after. A network that changed without having had such
a step would mean the retraining is not the repair it is meant to be.
Also scans every current checkpoint for a step that is not positive.

    python scripts/step_fix_report.py
"""
import glob
import json
import os

import torch

P = "gtype-family-species_"


def states_of(path):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    states = saved.get("models") or saved.get("state") or saved.get("states")
    return states if isinstance(states, dict) else {}


def bad_steps(path):
    """Keys of the networks of a checkpoint that hold a step <= 0."""
    bad = set()
    for key, state in states_of(path).items():
        if isinstance(state, dict) and any(k.endswith("quantizer.step") and float(v) <= 0 for k, v in state.items()):
            bad.add(str(key))
    return bad


def main():
    unexpected = 0
    print(f"{'tree':28s} {'bad':>3s} {'changed':>7s}  per read          per specimen      networks changed (validation accuracy)")
    for old_run in sorted(glob.glob("results/stepbug/runs/*.json") + glob.glob("results/stepbug/scaling/*.json")):
        scaling = "/scaling/" in old_run
        name = os.path.basename(old_run)
        new_run = os.path.join("results/scaling" if scaling else "results/runs", name)
        old_ckpt = os.path.join("checkpoints/stepbug/scaling" if scaling else "checkpoints/stepbug", name[:-5] + ".pt")
        label = ("453/" if scaling else "") + name[len(P):-5]
        if not os.path.exists(new_run):
            print(f"{label:28s} not retrained yet")
            continue
        old, new = json.load(open(old_run)), json.load(open(new_run))
        bad = bad_steps(old_ckpt)
        changed = [(a["node"], a["val_accuracy"], b["val_accuracy"]) for a, b in zip(old["nodes"], new["nodes"])
                   if a["val_accuracy"] != b["val_accuracy"]]
        if len(changed) > len(bad):
            unexpected += 1
        print(f"{label:28s} {len(bad):3d} {len(changed):7d}  "
              f"{100 * old['per_read']['hard_leaf']:6.2f} -> {100 * new['per_read']['hard_leaf']:6.2f}  "
              f"{100 * old['per_specimen']['hard_leaf']:6.2f} -> {100 * new['per_specimen']['hard_leaf']:6.2f}  "
              + ", ".join(f"{node} {a:.3f} -> {b:.3f}" for node, a, b in changed))
    print(f"trees in which more networks changed than had a bad step: {unexpected}")

    remaining = []
    for path in sorted(glob.glob("checkpoints/*.pt") + glob.glob("checkpoints/scaling/*.pt")):
        for key in sorted(bad_steps(path)):
            remaining.append(f"{os.path.basename(path)} {key}")
    print(f"networks with a step that is not positive among the current checkpoints: {len(remaining)}")
    for line in remaining:
        print("  ", line)


if __name__ == "__main__":
    main()
