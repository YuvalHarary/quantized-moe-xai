#!/usr/bin/env python3
"""
Does a difference between the stack and its unstacked networks cost accuracy?

Repeats one stacked training exactly as src/train_tree.py runs it and then, on
the validation reads of every node, reports

  * how often the unstacked network and the stack choose the same class,
  * how often the stack's class is one of the top-scoring classes of the
    unstacked network's integer scores (so that only tied scores separate them),
  * the same comparison in double precision, where differences caused by
    single-precision rounding at a quantization boundary should vanish,
  * the validation accuracy of both, which is what matters for the results:
    the unstacked network is the one evaluated, explained and deployed.

    python tests/diagnose_stack.py --bits 2 --fold 3 --hidden 64 32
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
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--bits", type=int, default=2)
    parser.add_argument("--fold", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden", type=int, nargs="+", default=[64, 32])
    parser.add_argument("--steps", type=int, default=9000)
    parser.add_argument("--reads", type=int, default=20000, help="validation reads per node")
    cli = parser.parse_args()
    args = argparse.Namespace(hidden=cli.hidden, bits=cli.bits, lr=2e-3, steps=cli.steps, batch_size=4096,
                              eval_every=1000, val_reads=100000, trunk=0)
    device = torch.device("cuda")
    data = Dataset("data/encoded", "data/manifests/genome_manifest.csv", ["gtype", "family", "species"], device)
    is_test, is_val = data.fold == cli.fold, data.fold == (cli.fold + 1) % 5
    specs, _ = build_specs(data, torch.nonzero(~is_test & ~is_val).flatten(), torch.nonzero(is_val).flatten())
    models, _, (stack, val_idx, val_tgt) = train_stacked(
        data, [s[1] for s in specs], [s[2] for s in specs], args, seed=1000 * cli.seed, log=lambda line: None)

    # The check of src/train_tree.py, as it is run there: every node's own first 2048 reads, all nodes in one call.
    with torch.no_grad():
        x = data.unpack(val_idx[:, :2048].reshape(-1)).view(len(specs), 2048, -1)
        stack_pred = stack(x).argmax(2)
        same = [(model(x[n]).argmax(1) == stack_pred[n]).float().mean().item() for n, model in enumerate(models)]
        top = []
        for n, model in enumerate(models):
            exact = model.exact_logits(x[n])
            top.append((exact.gather(1, stack_pred[n][:, None])[:, 0] == exact.max(1).values).float().mean().item())
        # The same reads, one node's reads in every slot of the stack.
        alone = []
        for n, model in enumerate(models):
            pred = stack(x[n].unsqueeze(0).expand(len(models), -1, -1))[n].argmax(1)
            alone.append((model(x[n]).argmax(1) == pred).float().mean().item())
        # The same call in double precision.
        stack.double()
        pred64 = stack(x.double()).argmax(2)
        same64 = [(model.double()(x[n].double()).argmax(1) == pred64[n]).float().mean().item() for n, model in enumerate(models)]
        stack.float()
        for model in models:
            model.float()
    worst = min(range(len(models)), key=lambda n: same[n])
    print(f"check as in train_tree.py on {torch.cuda.get_device_name(0)}: same class, worst node {min(same):.4f} "
          f"({data.node_name(*specs[worst][0])}), mean {sum(same) / len(same):.4f}; a top-scoring class, worst {min(top):.4f}; "
          f"one node's reads in every slot, worst {min(alone):.4f}; in double precision, worst {min(same64):.4f}")
    print("same class per node:", " ".join(f"{v:.3f}" for v in same))

    reads = min(cli.reads, val_idx.shape[1])
    rows = []
    with torch.no_grad():
        for n, model in enumerate(models):
            x = data.unpack(val_idx[n, :reads])
            target = val_tgt[n, :reads]
            # The stack evaluates all nodes at once; feed it this node's reads in every slot and keep slot n.
            def stack_class(dtype):
                out = []
                for start in range(0, reads, 2000):
                    chunk = x[start:start + 2000].to(dtype)
                    out.append(stack.to(dtype)(chunk.unsqueeze(0).expand(len(models), -1, -1))[n].argmax(1))
                stack.to(torch.float32)
                return torch.cat(out)
            s32, s64 = stack_class(torch.float32), stack_class(torch.float64)
            own32 = model(x).argmax(1)
            exact = model.exact_logits(x)
            own_exact = exact.argmax(1)
            own64 = model.double()(x.double()).argmax(1)
            model.float()
            top = exact.max(1).values
            rows.append({
                "node": data.node_name(*specs[n][0]), "classes": specs[n][1][2],
                "same": (own32 == s32).float().mean().item(),
                "among_top": (exact.gather(1, s32[:, None])[:, 0] == top).float().mean().item(),
                "same_double": (own64 == s64).float().mean().item(),
                "tied": ((exact == top[:, None]).sum(1) > 1).float().mean().item(),
                "acc_stack": (s32 == target).float().mean().item(),
                "acc_stack_double": (s64 == target).float().mean().item(),
                "acc_unstacked": (own_exact == target).float().mean().item(),
            })
    rows.sort(key=lambda r: r["among_top"])
    print(f"{cli.bits} bit, fold {cli.fold}, hidden {cli.hidden}: {len(rows)} nodes, {reads} validation reads each")
    print(f"{'node':32s} {'cls':>3s} {'same':>7s} {'top':>7s} {'same64':>7s} {'tied':>7s} {'acc stack':>9s} {'stack64':>8s} {'acc own':>8s}")
    for r in rows[:8]:
        print(f"{r['node'][:32]:32s} {r['classes']:3d} {r['same']:7.4f} {r['among_top']:7.4f} {r['same_double']:7.4f} "
              f"{r['tied']:7.4f} {r['acc_stack']:9.4f} {r['acc_stack_double']:8.4f} {r['acc_unstacked']:8.4f}")
    mean = lambda key: sum(r[key] for r in rows) / len(rows)
    print(f"mean over nodes: same {mean('same'):.4f}, among top {mean('among_top'):.4f}, same in double {mean('same_double'):.4f}, "
          f"accuracy stack {mean('acc_stack'):.4f} (double {mean('acc_stack_double'):.4f}), unstacked {mean('acc_unstacked'):.4f}")
    worst = max(rows, key=lambda r: r["acc_stack"] - r["acc_unstacked"])
    print(f"largest accuracy gap, stack minus unstacked: {worst['acc_stack'] - worst['acc_unstacked']:+.4f} ({worst['node']})")


if __name__ == "__main__":
    main()
