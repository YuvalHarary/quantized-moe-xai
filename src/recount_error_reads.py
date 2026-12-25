#!/usr/bin/env python3
"""
Decisions kept under the simulator's errors, for the reads that carry an error.

src/robustness_simulator.py reports the share of reads whose species is unchanged when the read carries the errors of
the read simulator. At the rate of the sequencer profile (0.2%) most 150-base reads carry no error at all, and such a
read necessarily keeps its decision. This script classifies both versions of every read of
results/error_pairs/fold0.tsv again (hard gating, no attribution) and reports, for each error rate,

  reads_with_error        reads whose sequence differs from the error-free read
  kept                    decisions kept over all reads (the figure of src/robustness_simulator.py; --stored names
                          the folder of its output, and the two are compared)
  kept_with_error         decisions kept among the reads with at least one error
  kept_one_error, kept_two_or_more   the same for reads with exactly one and with two or more substitutions
  kept_without_error      decisions kept among the reads without an error (1 by construction)

    python src/recount_error_reads.py --checkpoints checkpoints/gtype-family-species_b{32,8,4,2,1}_f0_s0_h64x32.pt \
        --stored results/robustness_sim_h64x32 --reads_out results/error_pairs/decisions_h64x32.tsv \
        --out results/error_pairs/kept_by_error_h64x32.csv

Runs on the CPU in about a minute (--device cuda to use a GPU).
"""

import argparse
import csv
import json
import os

import numpy as np
import torch

from encode_reads import encode_sequences
from explain import load_tree
from reject_root import classify
from tree import Dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--pairs", default="results/error_pairs/fold0.tsv")
    parser.add_argument("--stored", default=None, help="folder with the output of src/robustness_simulator.py (b<bits>.json)")
    parser.add_argument("--encoded_dir", default="data/encoded")
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--reads_out", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    device = torch.device(args.device)

    with open(args.pairs) as handle:
        pairs = list(csv.DictReader(handle, delimiter="\t"))
    shifts = sorted({int(row["shift"]) for row in pairs}, reverse=True)
    bit_shifts = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)

    def encode(sequences):
        packed = torch.from_numpy(encode_sequences(sequences)).to(device)
        return ((packed.unsqueeze(-1) >> bit_shifts) & 1).reshape(len(sequences), -1).float() * 2 - 1

    x_clean, x_noisy = encode([row["clean"] for row in pairs]), encode([row["noisy"] for row in pairs])
    differs = np.array([row["clean"] != row["noisy"] for row in pairs])
    hamming = np.array([sum(a != b for a, b in zip(row["clean"], row["noisy"])) for row in pairs])
    listed = np.array([int(row["substitutions"]) + int(row["insertions"]) + int(row["deletions"]) for row in pairs])
    assert (hamming == listed).all() and ((hamming > 0) == differs).all(), "the listed errors are not the differences"
    shift_of = np.array([int(row["shift"]) for row in pairs])
    kmers_changed = (x_clean != x_noisy).sum(1).cpu().numpy()

    data, per_read, summary = None, [], []
    for path in args.checkpoints:
        train_args = torch.load(path, map_location="cpu", weights_only=False)["args"]
        if data is None:
            data = Dataset(args.encoded_dir, args.genome_manifest, train_args["levels"], device)
            species_of = {s["accession"]: data.names["species"].index(s["species"]) for s in data.specimens}
            truth = np.array([species_of[row["accession"]] for row in pairs])
        models, _ = load_tree(path, data, device)
        with torch.no_grad():
            clean = classify(models, data, x_clean)[0].cpu().numpy()
            noisy = classify(models, data, x_noisy)[0].cpu().numpy()
        kept = clean == noisy
        assert kept[~differs].all()
        stored = {}
        if args.stored:
            with open(os.path.join(args.stored, f"b{train_args['bits']}.json")) as handle:
                saved = json.load(handle)
            assert saved["checkpoint"] == path, f"{args.stored} is for {saved['checkpoint']}"
            stored = {int(k): v for k, v in saved["errors"].items() if k != "errfree"}
        for shift in shifts:
            part = shift_of == shift
            error, one, more = part & differs, part & (hamming == 1), part & (hamming >= 2)
            row = {"checkpoint": os.path.basename(path), "bits": train_args["bits"], "shift": shift,
                   "substitution_rate": round(float(hamming[part].sum() / (150 * part.sum())), 5),
                   "reads": int(part.sum()), "reads_with_error": int(error.sum()),
                   "share_with_error": round(float(error.sum() / part.sum()), 4),
                   "kept": round(float(kept[part].mean()), 4), "decisions_changed": int((~kept[part]).sum()),
                   "kept_with_error": round(float(kept[error].mean()), 4) if error.any() else "",
                   "kept_without_error": round(float(kept[part & ~differs].mean()), 4) if (part & ~differs).any() else "",
                   "reads_one_error": int(one.sum()),
                   "kept_one_error": round(float(kept[one].mean()), 4) if one.any() else "",
                   "reads_two_or_more": int(more.sum()),
                   "kept_two_or_more": round(float(kept[more].mean()), 4) if more.any() else "",
                   "accuracy_error_free": round(float((clean[part] == truth[part]).mean()), 4),
                   "accuracy_with_errors": round(float((noisy[part] == truth[part]).mean()), 4),
                   "kept_with_error_clean_correct": round(float(kept[error & (clean == truth)].mean()), 4)
                   if (error & (clean == truth)).any() else "",
                   "kept_with_error_clean_wrong": round(float(kept[error & (clean != truth)].mean()), 4)
                   if (error & (clean != truth)).any() else "",
                   "kept_stored": round(stored[shift]["decision_kept"], 4) if shift in stored else ""}
            summary.append(row)
            print(row, flush=True)
        names = data.names["species"]
        for i, row in enumerate(pairs):
            per_read.append({"bits": train_args["bits"], "pair": row["pair"], "accession": row["accession"],
                             "shift": row["shift"], "substitutions": int(hamming[i]),
                             "kmers_changed": int(kmers_changed[i]), "species": names[truth[i]],
                             "species_error_free": names[clean[i]], "species_with_errors": names[noisy[i]],
                             "kept": int(kept[i])})

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    if args.reads_out:
        with open(args.reads_out, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(per_read[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(per_read)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
