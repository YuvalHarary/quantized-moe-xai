#!/usr/bin/env python3
"""
A reject class for a trained tree, by retraining its root alone.

A trained tree gives every read a species, including reads of the host or of
bacteria. Here the root, which separates the five genome types, is trained
again with a sixth class, "not a virus", on human and bacterial reads
(data/build_background.py). The other 29 networks are left untouched: the
tree is modular, so the open-world behaviour is added by replacing one
network.

The new root has the architecture, precision and schedule of the old one. It
is selected on the validation fold and on held-out background reads, and
tested on
  viral test reads    how many are wrongly rejected, and the species accuracy
                      of the tree with the new root, per read and per specimen
                      (rejected reads do not vote)
  background test     reads of human chromosomes and of bacterial genera the
                      root has not seen: how many are rejected

    python src/reject_root.py --checkpoint checkpoints/<name>.pt --out results/reject/<name>.json

The new root is saved beside the checkpoint as <name>_bgroot.pt.
"""

import argparse
import csv
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from explain import load_tree
from quant import QMLP
from tree import BalancedSampler, Dataset


def unpack_bits(packed):
    shifts = torch.arange(7, -1, -1, device=packed.device, dtype=torch.uint8)
    return ((packed.unsqueeze(-1) >> shifts) & 1).reshape(packed.shape[0], -1).float() * 2 - 1


def classify(models, data, x, reject_root=None):
    """Hard-gated species, family and path probability of each read. With a
    reject root, also whether the read is rejected; the genome type is then
    the root's best of its five viral classes."""
    nodes = data.nodes()
    widths = [len(data.names[level]) for level in data.levels]
    choice, logp_path = None, torch.zeros(x.shape[0], device=x.device, dtype=torch.float64)
    picks, rejected = [], None
    for depth in range(3):
        logp = torch.full((x.shape[0], widths[depth]), float("-inf"), device=x.device, dtype=torch.float64)
        for d, parent, children in nodes:
            if d != depth:
                continue
            rows = torch.arange(x.shape[0], device=x.device) if depth == 0 else torch.nonzero(choice == parent).flatten()
            if len(rows) == 0:
                continue
            if depth == 0 and reject_root is not None:
                full = F.log_softmax(reject_root.exact_logits(x), dim=1)
                rejected = full.argmax(1) == full.shape[1] - 1
                logp[:, children] = full[:, :-1]
            elif models[(d, parent)] is None:                   # a single child: no decision to take
                logp[rows[:, None], children[None, :]] = 0.0
            else:
                logp[rows[:, None], children[None, :]] = F.log_softmax(models[(d, parent)].exact_logits(x[rows]), dim=1)
        value, choice = logp.max(dim=1)
        logp_path += value
        picks.append(choice)
    return picks[2], picks[1], logp_path.exp(), rejected


def load_reject_root(checkpoint_path, device):
    """The reject root saved beside a tree checkpoint, or None."""
    path = checkpoint_path[:-3] + "_bgroot.pt"
    if not os.path.exists(path):
        return None
    saved = torch.load(path, map_location=device, weights_only=False)
    model = QMLP(1024, saved["hidden"], saved["classes"], saved["bits"]).to(device)
    model.load_state_dict(saved["state"])
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--background", default="data/background")
    parser.add_argument("--encoded_dir", default="data/encoded")
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--eval_every", type=int, default=500)
    args = parser.parse_args()

    device = torch.device("cuda")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["args"]
    data = Dataset(args.encoded_dir, args.genome_manifest, saved["levels"], device)
    models, _ = load_tree(args.checkpoint, data, device)
    fold, seed = saved["fold"], saved["seed"]
    val_fold = (fold + 1) % 5
    types = len(data.names[data.levels[0]])

    background = torch.from_numpy(np.load(os.path.join(args.background, "train_kmers.npy"))).to(device)
    order = torch.randperm(len(background), device=device, generator=torch.Generator(device=device).manual_seed(seed))
    bg_val, bg_train = background[order[:20000]], background[order[20000:]]
    bg_test = torch.from_numpy(np.load(os.path.join(args.background, "test_kmers.npy"))).to(device)
    bg_test_source = np.load(os.path.join(args.background, "test_source.npy"))
    with open(os.path.join(args.background, "sources.csv")) as handle:
        kind_of = {int(row["index"]): row["kind"] for row in csv.DictReader(handle)}

    # ---- train the six-class root ----
    generator = torch.Generator(device=device).manual_seed(seed)
    torch.manual_seed(seed)
    train = torch.nonzero((data.fold != fold) & (data.fold != val_fold)).flatten()
    val = torch.nonzero(data.fold == val_fold).flatten()
    sampler = BalancedSampler(train, data.labels[train, 0], types, generator)
    val_index, val_target = BalancedSampler(val, data.labels[val, 0], types,
                                            torch.Generator(device=device).manual_seed(seed + 1)).draw(100000)
    model = QMLP(1024, saved["hidden"], types + 1, saved["bits"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=saved["lr"])
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=saved["lr"], total_steps=saved["steps"],
                                                   pct_start=0.05, anneal_strategy="cos")
    n_background = saved["batch_size"] // (types + 1)
    reject = torch.full((n_background,), types, device=device)
    best, best_state = -1.0, None
    for step in range(1, saved["steps"] + 1):
        model.train()
        index, target = sampler.draw(saved["batch_size"] - n_background)
        rows = torch.randint(len(bg_train), (n_background,), device=device, generator=generator)
        x = torch.cat([data.unpack(index), unpack_bits(bg_train[rows])])
        loss = F.cross_entropy(model(x), torch.cat([target, reject]))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        model.clamp_latent_weights()
        if step % args.eval_every == 0 or step == saved["steps"]:
            model.eval()
            with torch.no_grad():
                viral = torch.cat([model(data.unpack(val_index[s:s + 16384])).argmax(1)
                                   for s in range(0, len(val_index), 16384)])
                # Mean accuracy over the six classes: five genome types and the background.
                score = (float((viral == val_target).float().mean()) * types
                         + float((model(unpack_bits(bg_val)).argmax(1) == types).float().mean())) / (types + 1)
            if score > best:
                best, best_state = score, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    torch.save({"state": best_state, "hidden": saved["hidden"], "bits": saved["bits"], "classes": types + 1,
                "fold": fold, "seed": seed}, args.checkpoint[:-3] + "_bgroot.pt")

    # ---- test ----
    test = torch.nonzero(data.fold == fold).flatten()
    n_specimens = len(data.specimens)
    n_species = len(data.names["species"])
    votes = {name: torch.zeros(n_specimens, n_species, device=device) for name in ("old", "new")}
    counts = {"old_species": 0, "new_species": 0, "rejected": 0, "old_type": 0, "new_type": 0}
    with torch.no_grad():
        for start in range(0, len(test), 32768):
            index = test[start:start + 32768]
            x = data.unpack(index)
            truth, specimen = data.labels[index], data.read_specimen[index]
            old_species, _, _, _ = classify(models, data, x)
            new_species, _, _, rejected = classify(models, data, x, reject_root=model)
            counts["old_species"] += int((old_species == truth[:, 2]).sum())
            counts["new_species"] += int(((new_species == truth[:, 2]) & ~rejected).sum())
            counts["rejected"] += int(rejected.sum())
            counts["old_type"] += int((models[(0, -1)].exact_logits(x).argmax(1) == truth[:, 0]).sum())
            counts["new_type"] += int((model.exact_logits(x).argmax(1) == truth[:, 0]).sum())
            votes["old"].index_put_((specimen, old_species), torch.ones(len(index), device=device), accumulate=True)
            keep = ~rejected
            votes["new"].index_put_((specimen[keep], new_species[keep]), torch.ones(int(keep.sum()), device=device),
                                    accumulate=True)
        in_test = torch.nonzero(data.spec_fold == fold).flatten()
        specimen_accuracy = {name: float((votes[name][in_test].argmax(1) == data.spec_labels[in_test, 2]).float().mean())
                             for name in votes}
        bg_pred = torch.cat([model.exact_logits(unpack_bits(bg_test[s:s + 32768])).argmax(1)
                             for s in range(0, len(bg_test), 32768)]).cpu().numpy()
    kinds = np.array([kind_of[int(s)] for s in bg_test_source])
    n = len(test)
    result = {
        "checkpoint": args.checkpoint, "bits": saved["bits"], "hidden": saved["hidden"], "fold": fold, "seed": seed,
        "validation_score": best,
        "viral_test_reads": n,
        "viral_rejected": counts["rejected"] / n,
        "genome_type_accuracy": {"old_root": counts["old_type"] / n, "new_root": counts["new_type"] / n},
        "species_per_read": {"old_root": counts["old_species"] / n, "new_root": counts["new_species"] / n},
        "species_per_specimen": {"old_root": specimen_accuracy["old"], "new_root": specimen_accuracy["new"]},
        "background_rejected": {kind: float((bg_pred[kinds == kind] == types).mean()) for kind in sorted(set(kinds))},
        "background_test_reads": {kind: int((kinds == kind).sum()) for kind in sorted(set(kinds))},
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(result, handle, indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
