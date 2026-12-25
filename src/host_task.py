#!/usr/bin/env python3
"""
Host of a virus from its reads, for species the network has never seen.

Every genome carries the host it was sampled from, reduced to four classes
(data/host_labels.py): human, other mammal, bird, other. One network of the
same design as the tree's networks is trained to give the host class of a
read. Folds are by species: all genomes of a species are in one fold, so the
host of a test read is predicted for a species absent from training, and the
network cannot answer by recognizing the species.

Reported per precision and fold, on the test species:
  per read, per specimen (majority vote), and the mean recall over the four
  classes, which is 0.25 for any constant answer
  two references that use no network: the most frequent class, and the most
  frequent host class among the training genomes of the read's true family
  (what a perfect family classifier followed by a lookup would give)

Explanation check. Vertebrate genomes are depleted in the dinucleotide CG and
viruses of vertebrates share the depletion, so CG content is a known signal of
host. For a sample of test reads, the Shapley attributions of the four class
outputs are computed, and for every class the mean attribution of the 5-mers
that contain CG is compared with that of the 5-mers that do not.

    python src/host_task.py --bits 4 --fold 0 --hidden 64 32 --out results/host/b4_f0.json
"""

import argparse
import collections
import csv
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from encode_reads import kmer_name
from explain import shapley_read
from quant import QMLP
from tree import BalancedSampler, Dataset

CLASSES = ["human", "mammal", "bird", "other"]


class ClassScorer:
    """Log-probability of every host class, in the form shapley_read expects."""

    def __init__(self, model):
        self.model, self.steps = model, [None] * len(CLASSES)

    @torch.no_grad()
    def __call__(self, x):
        return F.log_softmax(self.model(x), dim=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--bits", type=int, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden", type=int, nargs="+", default=[64, 32])
    parser.add_argument("--steps", type=int, default=9000)
    parser.add_argument("--batch_size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--eval_every", type=int, default=500)
    parser.add_argument("--explain_reads", type=int, default=400)
    parser.add_argument("--permutations", type=int, default=128)
    parser.add_argument("--encoded_dir", default="data/encoded")
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--host_labels", default="data/manifests/host_labels.csv")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    device = torch.device("cuda")
    data = Dataset(args.encoded_dir, args.genome_manifest, ["gtype", "family", "species"], device)
    with open(args.host_labels) as handle:
        host = {row["accession"]: row for row in csv.DictReader(handle)}
    spec_class = np.array([CLASSES.index(host[s["accession"]]["host_class"]) if host[s["accession"]]["host_class"]
                           else -1 for s in data.specimens])
    spec_fold = np.array([int(host[s["accession"]]["species_fold"]) for s in data.specimens])
    spec_family = np.array([s["family"] for s in data.specimens])
    read_class = torch.from_numpy(spec_class).to(device)[data.read_specimen]
    read_fold = torch.from_numpy(spec_fold).to(device)[data.read_specimen]
    labelled = read_class >= 0
    val_fold = (args.fold + 1) % 5
    train = torch.nonzero(labelled & (read_fold != args.fold) & (read_fold != val_fold)).flatten()
    val = torch.nonzero(labelled & (read_fold == val_fold)).flatten()
    test = torch.nonzero(labelled & (read_fold == args.fold)).flatten()

    # ---- train ----
    generator = torch.Generator(device=device).manual_seed(args.seed)
    torch.manual_seed(args.seed)
    model = QMLP(1024, args.hidden, len(CLASSES), args.bits).to(device)
    sampler = BalancedSampler(train, read_class[train], len(CLASSES), generator)
    val_index, val_target = BalancedSampler(val, read_class[val], len(CLASSES),
                                            torch.Generator(device=device).manual_seed(args.seed + 1)).draw(100000)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=args.steps,
                                                   pct_start=0.05, anneal_strategy="cos")
    best, best_state = -1.0, None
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
            with torch.no_grad():
                pred = torch.cat([model(data.unpack(val_index[s:s + 16384])).argmax(1)
                                  for s in range(0, len(val_index), 16384)])
            score = float((pred == val_target).float().mean())
            if score > best:
                best, best_state = score, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()

    # ---- test ----
    with torch.no_grad():
        pred = torch.cat([model(data.unpack(test[s:s + 32768])).argmax(1) for s in range(0, len(test), 32768)])
    truth, specimen = read_class[test], data.read_specimen[test]
    votes = torch.zeros(len(data.specimens), len(CLASSES), device=device)
    votes.index_put_((specimen, pred), torch.ones(len(test), device=device), accumulate=True)
    test_specimens = np.nonzero((spec_class >= 0) & (spec_fold == args.fold))[0]
    spec_pred = votes[torch.from_numpy(test_specimens).to(device)].argmax(1).cpu().numpy()
    spec_truth = spec_class[test_specimens]
    recall = [float((pred[truth == c] == c).float().mean()) for c in range(len(CLASSES)) if (truth == c).any()]
    spec_recall = [float((spec_pred[spec_truth == c] == c).mean()) for c in range(len(CLASSES)) if (spec_truth == c).any()]

    # References without a network.
    train_specimens = np.nonzero((spec_class >= 0) & (spec_fold != args.fold) & (spec_fold != val_fold))[0]
    most_frequent = collections.Counter(spec_class[train_specimens]).most_common(1)[0][0]
    by_family = collections.defaultdict(collections.Counter)
    for i in train_specimens:
        by_family[spec_family[i]][spec_class[i]] += 1
    family_guess = np.array([by_family[spec_family[i]].most_common(1)[0][0] if spec_family[i] in by_family
                             else most_frequent for i in test_specimens])

    # ---- explanation check: CG-containing 5-mers ----
    has_cg = torch.tensor(["CG" in kmer_name(i) for i in range(1024)], device=device)
    scorer = ClassScorer(model)
    chooser = np.random.default_rng(args.fold)
    test_cpu, truth_cpu = test.cpu().numpy(), truth.cpu().numpy()
    picked = np.concatenate([chooser.choice(test_cpu[truth_cpu == c], args.explain_reads // len(CLASSES), replace=False)
                             for c in range(len(CLASSES)) if (truth_cpu == c).sum() >= args.explain_reads])
    difference = []
    for read in picked:
        x = data.unpack(torch.tensor([int(read)], device=device))[0]
        present = torch.nonzero(x > 0).flatten()
        cg = has_cg[present]
        if int(cg.sum()) < 3 or int((~cg).sum()) < 3:
            continue
        phi, _, _ = shapley_read(scorer, present, args.permutations, generator)       # [m, classes]
        difference.append((phi[cg].mean(0) - phi[~cg].mean(0)).cpu().numpy())
    difference = np.array(difference)

    result = {
        "bits": args.bits, "fold": args.fold, "seed": args.seed, "hidden": args.hidden, "classes": CLASSES,
        "train_reads": len(train), "test_reads": len(test), "test_specimens": len(test_specimens),
        "test_species": len({data.specimens[i]["species"] for i in test_specimens}),
        "validation_accuracy": best,
        "per_read": float((pred == truth).float().mean()), "per_read_mean_recall": float(np.mean(recall)),
        "per_specimen": float((spec_pred == spec_truth).mean()), "per_specimen_mean_recall": float(np.mean(spec_recall)),
        "reference_most_frequent": float((spec_truth == most_frequent).mean()),
        "reference_family_lookup": float((family_guess == spec_truth).mean()),
        "reference_family_lookup_mean_recall": float(np.mean([(family_guess[spec_truth == c] == c).mean()
                                                              for c in range(len(CLASSES)) if (spec_truth == c).any()])),
        "cg_attribution": {"reads": len(difference),
                           "mean_difference": dict(zip(CLASSES, difference.mean(0).tolist())),
                           "share_of_reads_positive": dict(zip(CLASSES, (difference > 0).mean(0).tolist()))},
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(result, handle, indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
