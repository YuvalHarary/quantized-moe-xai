#!/usr/bin/env python3
"""
Train and evaluate the taxonomy tree at one bit width on one fold.

Every node is trained on its own, on the reads that truly belong beneath it,
with classes drawn at equal probability. The test fold holds whole genomes
the networks have never seen; the next fold is the validation fold used to
pick each node's best step.

Evaluation reports, per read and per specimen (majority vote over the
specimen's reads):
  node     accuracy of each level given the true parent (oracle routing)
  hard     every gate takes its argmax; one node per level is evaluated
  soft     leaf probability is the product of the gate probabilities along
           the path; every node is evaluated
A flat classifier over the leaves (--levels species) is the same script.
"""

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from quant import QMLP, weight_bits
from tree import BalancedSampler, Dataset


def train_node(data, read_index, local_labels, val_index, val_labels, num_classes, args, seed):
    device = data.device
    generator = torch.Generator(device=device).manual_seed(seed)
    torch.manual_seed(seed)
    model = QMLP(1024, args.hidden, num_classes, args.bits).to(device)
    sampler = BalancedSampler(read_index, local_labels, num_classes, generator)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=args.steps,
                                                   pct_start=0.05, anneal_strategy="cos")
    val_sampler = BalancedSampler(val_index, val_labels, num_classes,
                                  torch.Generator(device=device).manual_seed(seed + 1))
    val_idx, val_cls = val_sampler.draw(args.val_reads)

    best_acc, best_state = -1.0, None
    for step in range(1, args.steps + 1):
        model.train()
        index, target = sampler.draw(args.batch_size)
        loss = F.cross_entropy(model(data.unpack(index)), target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        model.clamp_latent_weights()
        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            correct = 0
            with torch.no_grad():
                for start in range(0, len(val_idx), 16384):
                    chunk = slice(start, start + 16384)
                    correct += (model(data.unpack(val_idx[chunk])).argmax(1) == val_cls[chunk]).sum().item()
            acc = correct / len(val_idx)
            if acc > best_acc:
                best_acc = acc
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model, best_acc


def build_specs(data, train_index, val_index):
    """Training and validation reads of every node that has a decision to make.
    Returns (specs, models): specs is a list of (key, train, validation) with
    each subset as (read_index, local_labels, num_classes); models maps the
    keys of single-child nodes to None, since they decide nothing."""
    device = data.device
    specs, models = [], {}
    for depth, parent, children in data.nodes():
        local = torch.full((len(data.names[data.levels[depth]]),), -1, device=device, dtype=torch.long)
        local[children] = torch.arange(len(children), device=device)

        def subset(index, depth=depth, parent=parent, local=local, count=len(children)):
            keep = index if depth == 0 else index[data.labels[index, depth - 1] == parent]
            return keep, local[data.labels[keep, depth]], count

        if len(children) == 1:
            models[(depth, parent)] = None
            continue
        specs.append(((depth, parent), subset(train_index), subset(val_index)))
    return specs, models


def majority(pred, specimen, num_specimens, num_classes):
    """Most frequent prediction of each specimen's reads."""
    votes = torch.zeros(num_specimens, num_classes, device=pred.device)
    votes.index_put_((specimen, pred), torch.ones_like(pred, dtype=torch.float), accumulate=True)
    return votes.argmax(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--encoded_dir", default="data/encoded")
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--levels", nargs="+", default=["gtype", "family", "species"])
    parser.add_argument("--bits", type=int, default=32, choices=[1, 2, 4, 8, 32])
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--k_folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden", type=int, nargs="+", default=[1024, 128])
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch_size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--eval_every", type=int, default=500)
    parser.add_argument("--val_reads", type=int, default=100000)
    parser.add_argument("--out_dir", default="results/runs")
    parser.add_argument("--checkpoint_dir", default="checkpoints")
    parser.add_argument("--tag", default="")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--trunk", type=int, default=0,
                        help="width of a first layer shared by all networks of the tree (0: every network has its own)")
    parser.add_argument("--stacked", action="store_true",
                        help="train all classifiers in one stacked network (same method, much faster)")
    args = parser.parse_args()
    args.hidden = [width for width in args.hidden if width > 0]     # "--hidden 0": no hidden layer, a linear classifier
    if args.trunk:
        # With a shared first layer, --hidden describes each node's own head.
        assert args.stacked, "--trunk requires --stacked"
        args.head_hidden = args.hidden
        args.hidden = [args.trunk] + args.head_hidden                 # what each unstacked node looks like

    device = torch.device(args.device)
    started = time.time()
    data = Dataset(args.encoded_dir, args.genome_manifest, args.levels, device)
    test_fold, val_fold = args.fold, (args.fold + 1) % args.k_folds
    is_test, is_val = data.fold == test_fold, data.fold == val_fold
    train_index = torch.nonzero(~is_test & ~is_val).flatten()
    val_index = torch.nonzero(is_val).flatten()
    test_index = torch.nonzero(is_test).flatten()
    depth_count = len(args.levels)
    leaf_classes = len(data.names[args.levels[-1]])

    # ---- training: one classifier per internal node --------------------------------
    nodes, report_nodes = data.nodes(), []
    stack_agreement = stack_agreement_up_to_ties = stack_agreement_double = None
    specs, models = build_specs(data, train_index, val_index)

    if args.stacked:
        from stacked import train_stacked
        trained, val_accs, (stack, val_idx, val_tgt) = train_stacked(
            data, [s[1] for s in specs], [s[2] for s in specs], args, seed=1000 * args.seed,
            log=lambda line: print(f"[{args.bits:>2}b fold {args.fold}] {line}", flush=True))
        # The unstacked networks must compute what the stack computed, and the
        # check has to tell a real difference from two harmless ones that
        # appear at low bit widths (tests/diagnose_stack.py measures both):
        #
        #   Tied scores. The output score of a quantized network is a whole
        #   number of steps, so two classes can score exactly the same (16% of
        #   the reads of one weak 2-bit node). Floating point then picks one of
        #   them by rounding, and the stack and the unstacked network need not
        #   pick the same. Evaluation breaks ties by a fixed rule on the
        #   integer scores (QMLP.exact_logits).
        #
        #   Rounding at a quantization boundary. An activation within
        #   single-precision rounding error of a boundary may round to either
        #   side, depending on the order of the floating-point operations.
        #
        # Both vanish in double precision, where the two must agree; that is
        # what stops the run. The single-precision figures are recorded. The
        # unstacked networks are the ones evaluated, explained and deployed,
        # and their accuracy equals the stack's (0.8744 against 0.8745 over
        # the nodes of the run that prompted this check).
        with torch.no_grad():
            x = data.unpack(val_idx[:, :2048].reshape(-1)).view(len(specs), 2048, -1)
            stack_pred = stack(x).argmax(2)
            stack_agreement = min((model(x[n]).argmax(1) == stack_pred[n]).float().mean().item()
                                  for n, model in enumerate(trained))
            among_top = []
            for n, model in enumerate(trained):
                exact = model.exact_logits(x[n])
                chosen = exact.gather(1, stack_pred[n].unsqueeze(1)).squeeze(1)
                among_top.append((chosen == exact.max(1).values).float().mean().item())
            stack_agreement_up_to_ties = min(among_top)
            double_pred = stack.double()(x.double()).argmax(2)
            stack_agreement_double = min((model.double()(x[n].double()).argmax(1) == double_pred[n]).float().mean().item()
                                         for n, model in enumerate(trained))
            stack.float()
            for model in trained:
                model.float()
            print(f"stack check, worst node: same class on {stack_agreement:.4f} of reads, a top-scoring class on "
                  f"{stack_agreement_up_to_ties:.4f}, same class in double precision on {stack_agreement_double:.4f}", flush=True)
            assert stack_agreement_double > 0.999, (
                f"unstacked networks disagree with the stack in double precision ({stack_agreement_double:.4f}; "
                f"single precision {stack_agreement:.4f}, up to ties {stack_agreement_up_to_ties:.4f})")
        for (key, tr, _), model, val_acc in zip(specs, trained, val_accs):
            models[key] = model
            report_nodes.append({"node": data.node_name(*key), "depth": key[0], "classes": tr[2],
                                 "train_reads": len(tr[0]), "val_accuracy": val_acc})
    else:
        for node_id, (key, tr, va) in enumerate(specs):
            t0 = time.time()
            model, val_acc = train_node(data, tr[0], tr[1], va[0], va[1], tr[2], args,
                                        seed=1000 * args.seed + node_id)
            models[key] = model
            report_nodes.append({"node": data.node_name(*key), "depth": key[0], "classes": tr[2],
                                 "train_reads": len(tr[0]), "val_accuracy": val_acc,
                                 "seconds": time.time() - t0})
            print(f"[{args.bits:>2}b fold {args.fold}] {data.node_name(*key):<22} "
                  f"{tr[2]:>3} classes  val {val_acc:.4f}  {time.time() - t0:5.1f}s", flush=True)
    train_seconds = time.time() - started

    # ---- evaluation on the test fold ------------------------------------------------
    truth = data.labels[test_index]                                # [n, levels]
    n = len(test_index)
    hard_pred = torch.zeros(n, depth_count, dtype=torch.long, device=device)
    oracle_pred = torch.zeros(n, depth_count, dtype=torch.long, device=device)
    soft_leaf = torch.zeros(n, dtype=torch.long, device=device)
    with torch.no_grad():
        for start in range(0, n, 16384):
            rows = slice(start, start + 16384)
            x = data.unpack(test_index[rows])
            batch = x.shape[0]
            # log-probability of every class of every level, given its parent
            cond = []
            for depth in range(depth_count):
                width = len(data.names[args.levels[depth]])
                logp = torch.zeros(batch, width, device=device)
                for (d, parent, children) in nodes:
                    if d != depth:
                        continue
                    model = models[(d, parent)]
                    if model is not None:
                        logp[:, children] = F.log_softmax(model(x), dim=1)
                cond.append(logp)
            # soft: joint log-probability down the tree
            joint = cond[0]
            for depth in range(1, depth_count):
                joint = joint[:, data.parent[depth]] + cond[depth]
            soft_leaf[rows] = joint.argmax(1)
            # hard and oracle: restrict each level to the children of a parent
            for depth in range(depth_count):
                if depth == 0:
                    hard_pred[rows, 0] = cond[0].argmax(1)
                    oracle_pred[rows, 0] = hard_pred[rows, 0]
                    continue
                for chosen, out in ((hard_pred[rows, depth - 1], hard_pred),
                                    (truth[rows, depth - 1], oracle_pred)):
                    allowed = data.parent[depth].unsqueeze(0) == chosen.unsqueeze(1)
                    out[rows, depth] = cond[depth].masked_fill(~allowed, float("-inf")).argmax(1)

    specimen = data.read_specimen[test_index]
    spec_ids = torch.unique(specimen)
    remap = torch.full((int(specimen.max()) + 1,), -1, device=device, dtype=torch.long)
    remap[spec_ids] = torch.arange(len(spec_ids), device=device)
    spec_local = remap[specimen]
    spec_truth = data.spec_labels[spec_ids]

    def read_acc(pred, depth):
        return (pred == truth[:, depth]).float().mean().item()

    def spec_acc(pred, depth):
        width = len(data.names[args.levels[depth]])
        return (majority(pred, spec_local, len(spec_ids), width) == spec_truth[:, depth]).float().mean().item()

    leaf = depth_count - 1
    result = {
        "levels": args.levels, "bits": args.bits, "fold": args.fold, "seed": args.seed,
        "hidden": args.hidden, "stacked": args.stacked, "stack_agreement": stack_agreement, "stack_agreement_up_to_ties": stack_agreement_up_to_ties, "stack_agreement_double": stack_agreement_double, "steps": args.steps, "batch_size": args.batch_size, "lr": args.lr,
        "test_reads": n, "test_specimens": len(spec_ids), "leaf_classes": leaf_classes,
        "classifiers": sum(m is not None for m in models.values()),
        # A shared first layer is stored once, not once per network.
        "weight_bits": (sum(weight_bits(m) for m in models.values() if m is not None)
                        - (sum(m is not None for m in models.values()) - 1) * 1024 * args.trunk * args.bits
                        if args.trunk else sum(weight_bits(m) for m in models.values() if m is not None)),
        "trunk": args.trunk,
        "per_read": {
            "oracle_by_level": {args.levels[d]: read_acc(oracle_pred[:, d], d) for d in range(depth_count)},
            "hard_by_level": {args.levels[d]: read_acc(hard_pred[:, d], d) for d in range(depth_count)},
            "hard_leaf": read_acc(hard_pred[:, leaf], leaf),
            "soft_leaf": read_acc(soft_leaf, leaf),
        },
        "per_specimen": {
            "hard_by_level": {args.levels[d]: spec_acc(hard_pred[:, d], d) for d in range(depth_count)},
            "hard_leaf": spec_acc(hard_pred[:, leaf], leaf),
            "soft_leaf": spec_acc(soft_leaf, leaf),
        },
        "nodes": report_nodes,
        "train_seconds": train_seconds, "total_seconds": time.time() - started,
    }
    name = f"{'-'.join(args.levels)}_b{args.bits}_f{args.fold}_s{args.seed}{args.tag}"
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, name + ".json"), "w") as handle:
        json.dump(result, handle, indent=1)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    torch.save({"args": vars(args), "names": data.names,
                "models": {f"{d}:{p}": m.state_dict() for (d, p), m in models.items() if m is not None}},
               os.path.join(args.checkpoint_dir, name + ".pt"))
    print(json.dumps({k: result[k] for k in ("per_read", "per_specimen", "train_seconds")}, indent=1))


if __name__ == "__main__":
    main()
