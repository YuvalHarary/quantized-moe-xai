#!/usr/bin/env python3
"""
How stable a tree's decisions and explanations are: sequencing errors and
decision fragility.

Works on the reads a reference attribution file already explains
(src/explain.py), so the clean explanation of every read is at hand.

Sequencing errors. The read's sequence is recovered from its specimen file,
each base is replaced by a different base with probability r, and the read is
encoded and explained again. Reported per error rate:
  accuracy          the hard-gated species is the true one
  decision_kept     the hard-gated species is the one of the clean read
  kmers_shared      Jaccard overlap of the 5-mers of the noisy and clean read
  agreement         rank agreement of the two explanations over the 5-mers
                    present in both reads
  top10_shared      share of the clean read's ten strongest 5-mers that are
                    among the noisy read's ten strongest
Rate 0 repeats the explanation of the clean read with this script's number of
permutations: it is the ceiling the other rates are read against.

Decision fragility. On the clean read, 5-mers are removed one at a time,
strongest evidence first by the reference attribution, until the hard-gated
species changes; the number removed is how much of its evidence the decision
can lose. The same is done in random order. Sufficiency is the reverse: the
number of strongest 5-mers that, alone in an otherwise empty read, already
give the read's species. Both are computed for correctly classified reads.

    python src/robustness.py --checkpoint checkpoints/<name>.pt \
        --reference results/attribution/<name>_p0.npz --out results/robustness/<name>.json
"""

import argparse
import json
import os

import numpy as np
import torch

from analyse_attribution import spearman
from encode_reads import encode_sequences, read_fastq
from explain import PathScorer, load_tree, shapley_read
from real_reads import classify
from tree import Dataset


def substitute(sequence, rate, rng):
    bases = np.frombuffer(sequence.encode("ascii"), dtype=np.uint8).copy()
    hit = np.nonzero(rng.random(len(bases)) < rate)[0]
    for position in hit:
        options = [b for b in b"ACGT" if b != bases[position]]
        bases[position] = options[rng.integers(len(options))]
    return bases.tobytes().decode("ascii")


def first_change(models, data, present, order, target):
    """Number of 5-mers removed, in `order`, when the hard-gated species first
    differs from `target`; len(present) + 1 if it never does."""
    m = len(present)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(m, device=order.device)
    removed = rank.unsqueeze(0) < torch.arange(1, m + 1, device=order.device).unsqueeze(1)   # [steps, m]
    x = -torch.ones(m, 1024, device=order.device)
    x[:, present] = (~removed).float() * 2 - 1
    species = classify(models, data, x)[0]
    changed = torch.nonzero(species != target).flatten()
    return int(changed[0]) + 1 if len(changed) else m + 1


def first_match(models, data, present, order, target):
    """Number of 5-mers, added to the empty read in `order`, when the
    hard-gated species first equals `target`."""
    m = len(present)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(m, device=order.device)
    added = rank.unsqueeze(0) < torch.arange(1, m + 1, device=order.device).unsqueeze(1)
    x = -torch.ones(m, 1024, device=order.device)
    x[:, present] = added.float() * 2 - 1
    species = classify(models, data, x)[0]
    match = torch.nonzero(species == target).flatten()
    return int(match[0]) + 1 if len(match) else m + 1


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--encoded_dir", default="data/encoded")
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--reads", type=int, default=468)
    parser.add_argument("--permutations", type=int, default=128)
    parser.add_argument("--rates", type=float, nargs="+", default=[0.0, 0.005, 0.01, 0.02, 0.05])
    args = parser.parse_args()

    device = torch.device("cuda")
    train_args = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["args"]
    data = Dataset(args.encoded_dir, args.genome_manifest, train_args["levels"], device)
    models, _ = load_tree(args.checkpoint, data, device)
    reference = np.load(args.reference)
    step = max(1, len(reference["read_index"]) // args.reads)
    rows = np.arange(0, len(reference["read_index"]), step)[:args.reads]
    generator = torch.Generator(device=device).manual_seed(2)
    rng = np.random.default_rng(2)
    shifts = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)
    read_specimen = data.read_specimen.cpu().numpy()
    fastq_cache = {}

    per_rate = {rate: {"accuracy": [], "decision_kept": [], "kmers_shared": [], "agreement": [], "top10_shared": []}
                for rate in args.rates}
    fragility = {"removed_by_attribution": [], "removed_at_random": [], "sufficient_by_attribution": [],
                 "sufficient_at_random": [], "kmers": []}
    with torch.no_grad():
        for row in rows:
            read = int(reference["read_index"][row])
            labels = data.labels[read]
            truth = int(labels[2])
            x_clean = data.unpack(torch.tensor([read], device=device))
            present = torch.nonzero(x_clean[0] > 0).flatten()
            m = len(present)
            if m < 14:
                continue
            ref_full = torch.from_numpy(reference["phi"][row].sum(1)).to(device)      # [1024]
            clean_species = int(classify(models, data, x_clean)[0][0])

            # ---- fragility, for correctly classified reads ----
            if clean_species == truth:
                by_attribution = torch.argsort(ref_full[present], descending=True)
                random_order = torch.randperm(m, device=device, generator=generator)
                fragility["removed_by_attribution"].append(first_change(models, data, present, by_attribution, truth))
                fragility["removed_at_random"].append(first_change(models, data, present, random_order, truth))
                fragility["sufficient_by_attribution"].append(first_match(models, data, present, by_attribution, truth))
                fragility["sufficient_at_random"].append(first_match(models, data, present, random_order, truth))
                fragility["kmers"].append(m)

            # ---- sequencing errors ----
            spec = int(read_specimen[read])
            info = data.specimens[spec]
            if spec not in fastq_cache:
                fastq_cache[spec] = read_fastq(info["r1_path"]) + read_fastq(info["r2_path"])
            sequence = fastq_cache[spec][read - int(info["first_read"])]
            scorer = PathScorer(data, models, labels)
            top_clean = set(present[torch.argsort(ref_full[present], descending=True)[:10]].tolist())
            for rate in args.rates:
                noisy = substitute(sequence, rate, rng) if rate > 0 else sequence
                packed = torch.from_numpy(encode_sequences([noisy])).to(device)
                x = ((packed.unsqueeze(-1) >> shifts) & 1).reshape(1, -1).float() * 2 - 1
                if rate == 0:
                    assert bool((x == x_clean).all()), "the recovered sequence is not the encoded read"
                noisy_present = torch.nonzero(x[0] > 0).flatten()
                species = int(classify(models, data, x)[0][0])
                phi, _, _ = shapley_read(scorer, noisy_present, args.permutations, generator)
                phi_full = torch.zeros(1024, device=device)
                phi_full[noisy_present] = phi.sum(1)
                both = torch.nonzero((x[0] > 0) & (x_clean[0] > 0)).flatten()
                union = int(((x[0] > 0) | (x_clean[0] > 0)).sum())
                top_noisy = set(noisy_present[torch.argsort(phi.sum(1), descending=True)[:10]].tolist())
                stats = per_rate[rate]
                stats["accuracy"].append(species == truth)
                stats["decision_kept"].append(species == clean_species)
                stats["kmers_shared"].append(len(both) / union)
                if len(both) >= 10:
                    stats["agreement"].append(spearman(phi_full[both].cpu().numpy().astype(np.float64),
                                                       ref_full[both].cpu().numpy().astype(np.float64)))
                stats["top10_shared"].append(len(top_clean & top_noisy) / 10)

    kmers = np.array(fragility["kmers"], dtype=np.float64)
    result = {
        "checkpoint": args.checkpoint, "bits": train_args["bits"], "hidden": train_args["hidden"],
        "reads": len(per_rate[args.rates[0]]["accuracy"]), "permutations": args.permutations,
        "errors": {str(rate): {key: float(np.nanmean(values)) for key, values in stats.items()}
                   for rate, stats in per_rate.items()},
        "fragility": {"reads": len(kmers), "median_kmers": float(np.median(kmers)),
                      **{key: {"median": float(np.median(fragility[key])),
                               "median_share_of_read": float(np.median(np.array(fragility[key]) / kmers)),
                               "quartiles": [float(q) for q in np.percentile(fragility[key], [25, 75])]}
                         for key in ("removed_by_attribution", "removed_at_random",
                                     "sufficient_by_attribution", "sufficient_at_random")}},
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(result, handle, indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
