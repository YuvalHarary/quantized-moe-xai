#!/usr/bin/env python3
"""
Stability of decisions and explanations under the errors of the read simulator.

src/simulate_error_pairs.py stores test reads twice: without errors, and with
the errors that ART draws from the profile of the sequencer, at the error rate
of the profile and at rates scaled up through the quality scores. This script
classifies and explains both versions of every read and compares them, so that
the only difference within a comparison is the simulator's errors.

For each read:
  reference   Shapley values of the error-free read, --reference_permutations
  errfree     a second, independent estimate for the error-free read with
              --permutations: the estimator noise, the upper bound of the
              agreement at this number of permutations
  each shift  the read with errors, explained with --permutations

Reported per quality shift, as in src/robustness.py:
  substitution_rate  share of the bases that the simulator changed
  accuracy           the hard-gated species is the true one
  decision_kept      the hard-gated species is that of the error-free read
  kmers_shared       Jaccard overlap of the 5-mers of the two versions
  agreement          rank agreement with the reference over the 5-mers present
                     in both versions
  top10_shared       share of the reference's ten strongest 5-mers that are
                     among the ten strongest of the compared explanation

    python src/robustness_simulator.py --checkpoint checkpoints/<name>.pt \
        --pairs results/error_pairs/fold0.tsv --out results/robustness_sim/<name>.json
"""

import argparse
import csv
import json
import os

import numpy as np
import torch

from analyse_attribution import spearman
from encode_reads import encode_sequences
from explain import PathScorer, load_tree, shapley_read
from real_reads import classify
from tree import Dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--encoded_dir", default="data/encoded")
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--permutations", type=int, default=128)
    parser.add_argument("--reference_permutations", type=int, default=512)
    parser.add_argument("--reads", type=int, default=0, help="use only the first N reads (0: all)")
    args = parser.parse_args()

    device = torch.device("cuda")
    train_args = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["args"]
    data = Dataset(args.encoded_dir, args.genome_manifest, train_args["levels"], device)
    models, _ = load_tree(args.checkpoint, data, device)
    specimen_of = {}
    for index, row in enumerate(data.specimens):
        specimen_of.setdefault(row["accession"], index)

    pairs = {}
    with open(args.pairs) as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            pairs.setdefault(int(row["pair"]), []).append(row)
    order = sorted(pairs)[:args.reads or None]
    shifts = [int(row["shift"]) for row in pairs[order[0]]]

    bit_shifts = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)

    def encode(sequence):
        packed = torch.from_numpy(encode_sequences([sequence])).to(device)
        return ((packed.unsqueeze(-1) >> bit_shifts) & 1).reshape(1, -1).float() * 2 - 1

    keys = ["errfree"] + [str(shift) for shift in shifts]
    stats = {key: {"accuracy": [], "decision_kept": [], "kmers_shared": [], "agreement": [], "top10_shared": [],
                   "substitutions": 0, "bases": 0} for key in keys}
    generator = torch.Generator(device=device).manual_seed(2)
    reference_generator = torch.Generator(device=device).manual_seed(0)
    used = 0
    with torch.no_grad():
        for pair in order:
            rows = pairs[pair]
            spec = specimen_of[rows[0]["accession"]]
            assert int(data.spec_fold[spec]) == train_args["fold"], "the read is not from the test fold of the model"
            labels = data.spec_labels[spec]
            truth = int(labels[2])
            clean = rows[0]["clean"]
            assert all(row["clean"] == clean for row in rows), "the error-free read differs between shifts"
            x_clean = encode(clean)
            present = torch.nonzero(x_clean[0] > 0).flatten()
            if len(present) < 14:
                continue
            used += 1
            scorer = PathScorer(data, models, labels)
            clean_species = int(classify(models, data, x_clean)[0][0])
            ref, _, _ = shapley_read(scorer, present, args.reference_permutations, reference_generator)
            ref_full = torch.zeros(1024, device=device)
            ref_full[present] = ref.sum(1)
            top_ref = set(present[torch.argsort(ref_full[present], descending=True)[:10]].tolist())

            versions = [("errfree", clean, 0)] + [(str(int(row["shift"])), row["noisy"], int(row["substitutions"]))
                                                  for row in rows]
            for key, sequence, substitutions in versions:
                x = x_clean if key == "errfree" else encode(sequence)
                now = torch.nonzero(x[0] > 0).flatten()
                species = int(classify(models, data, x)[0][0])
                phi, _, _ = shapley_read(scorer, now, args.permutations, generator)
                phi_full = torch.zeros(1024, device=device)
                phi_full[now] = phi.sum(1)
                both = torch.nonzero((x[0] > 0) & (x_clean[0] > 0)).flatten()
                union = int(((x[0] > 0) | (x_clean[0] > 0)).sum())
                top_now = set(now[torch.argsort(phi.sum(1), descending=True)[:10]].tolist())
                s = stats[key]
                s["accuracy"].append(species == truth)
                s["decision_kept"].append(species == clean_species)
                s["kmers_shared"].append(len(both) / union)
                if len(both) >= 10:
                    s["agreement"].append(spearman(phi_full[both].cpu().numpy().astype(np.float64),
                                                   ref_full[both].cpu().numpy().astype(np.float64)))
                s["top10_shared"].append(len(top_ref & top_now) / 10)
                s["substitutions"] += substitutions
                s["bases"] += len(sequence)

    result = {
        "checkpoint": args.checkpoint, "bits": train_args["bits"], "hidden": train_args["hidden"],
        "pairs": args.pairs, "reads": used, "permutations": args.permutations,
        "reference_permutations": args.reference_permutations,
        "errors": {key: {"substitution_rate": s["substitutions"] / max(s["bases"], 1),
                         **{name: float(np.nanmean(s[name])) for name in
                            ("accuracy", "decision_kept", "kmers_shared", "agreement", "top10_shared")}}
                   for key, s in stats.items()},
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(result, handle, indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
