#!/usr/bin/env python3
"""
The public sequencing runs by library type, and what the trees predict for the runs they miss.

Without --checkpoints, the script reads results/real_reads.json (src/real_reads.py) and writes, for every tree and for
Kraken2, the number of runs whose species the vote of all reads names, by library type and by the share of viral reads
(at least 10%, below 10%, no detectable virus):

    python src/recount_real_runs.py --out results/real_reads_by_library.csv

results/real_reads.json holds whether a vote is right but not the species that won it. With --checkpoints, the script
classifies the cropped reads of every run again (data/sra/cropped/<run>.fa, with the Kraken2 assignment <run>.k2 beside
it, both written by src/real_reads.py) and writes for each run and tree the species with the most votes and its share,
the share and rank of the labeled species, and the same over the viral reads (the reads that Kraken2 assigns to the
labeled species). The votes are checked against results/real_reads.json.

    python src/recount_real_runs.py --checkpoints checkpoints/gtype-family-species_b{32,4}_f0_s0_h64x32.pt \
        --votes_out results/real_reads_votes.csv --out results/real_reads_by_library.csv

Runs on the CPU (--device cuda to use a GPU).
"""

import argparse
import csv
import json
import os

import numpy as np

LIBRARY = {"WGS": "WGS", "RNA-Seq": "RNA-Seq", "AMPLICON": "Amplicon", "Targeted-Capture": "Capture", "OTHER": "Other"}
ABUNDANT = 0.10


def group_of(run, detectable):
    if not detectable:
        return "no detectable virus"
    return "at least 10% viral" if run["kraken2"]["true_species_share"] >= ABUNDANT else "below 10% viral"


def by_library(result, out):
    runs = {r["run"]: r for r in result["runs"]}
    detectable = {p["run"]: "viral_reads" in p for p in result["trees"][0]["per_run"]}
    rows = []
    systems = [(f"{'x'.join(map(str, t['summary']['hidden']))} tree, {t['summary']['bits']} bit",
                {p["run"]: (p["all"]["call_correct"], p["confident"]["call_correct"]) for p in t["per_run"]})
               for t in result["trees"]]
    systems.append(("Kraken2", {name: (r["kraken2"]["call_correct"], "") for name, r in runs.items()}))
    for system, calls in systems:
        for group in ("at least 10% viral", "below 10% viral", "no detectable virus"):
            for library in list(dict.fromkeys(LIBRARY.values())) + ["all", "all but Amplicon"]:
                part = [name for name, r in runs.items() if group_of(r, detectable[name]) == group and
                        (library == "all" or LIBRARY[r["strategy"]] == library or
                         (library == "all but Amplicon" and LIBRARY[r["strategy"]] != "Amplicon"))]
                rows.append({"system": system, "viral_share": group, "library": library, "runs": len(part),
                             "identified_all_reads": sum(calls[name][0] for name in part),
                             "identified_confident_reads": sum(calls[name][1] for name in part)
                             if system != "Kraken2" else ""})
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if row["viral_share"] == "at least 10% viral" and row["runs"]:
            print(row)
    print("wrote", out)


def votes(result, args):
    import torch
    from explain import load_tree
    from encode_reads import encode_sequences
    from kraken2_baseline import lineage, load_taxonomy
    from reject_root import classify
    from tree import Dataset

    device = torch.device(args.device)
    runs = result["runs"]
    with open(args.genome_manifest) as handle:
        species_taxid = {g["species"]: int(g["species_tax_id"]) for g in csv.DictReader(handle)}
    parent, rank = load_taxonomy(args.taxonomy)
    species_of = {}
    packed, viral = [], []
    for r in runs:
        with open(os.path.join(args.cropped, r["run"] + ".fa")) as handle:
            reads = [line.strip() for line in handle if not line.startswith(">")]
        assert len(reads) == r["reads_used"], f"{r['run']}: {len(reads)} reads, {r['reads_used']} in the results"
        packed.append(encode_sequences(reads))
        hit = np.zeros(len(reads), dtype=bool)
        with open(os.path.join(args.cropped, r["run"] + ".k2")) as handle:
            for line in handle:
                status, name, taxid = line.split("\t")[:3]
                if status != "C":
                    continue
                taxid = int(taxid)
                if taxid not in species_of:
                    species_of[taxid] = next((t for t in lineage(taxid, parent) if rank.get(t) == "species"), None)
                hit[int(name)] = species_of[taxid] == species_taxid[r["species"]]
        assert abs(hit.mean() - r["kraken2"]["true_species_share"]) < 1e-9, \
            f"{r['run']}: the Kraken2 assignment on disk is not that of the results"
        viral.append(hit)
    print(f"{len(runs)} runs read; the Kraken2 assignments agree with {args.results}", flush=True)

    stored = {t["summary"]["checkpoint"]: {p["run"]: p for p in t["per_run"]} for t in result["trees"]}
    rows, data = [], None
    for path in args.checkpoints:
        train_args = torch.load(path, map_location="cpu", weights_only=False)["args"]
        if data is None:
            data = Dataset(args.encoded_dir, args.genome_manifest, train_args["levels"], device)
            shifts = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)
            names = data.names["species"]
        models, _ = load_tree(path, data, device)
        mismatches = 0
        with torch.no_grad():
            for i, r in enumerate(runs):
                bits = (torch.from_numpy(packed[i]).to(device).unsqueeze(-1) >> shifts) & 1
                x = bits.reshape(len(packed[i]), -1).float() * 2 - 1
                species = classify(models, data, x)[0].cpu().numpy()
                truth = names.index(r["species"])
                counts = np.bincount(species, minlength=len(names))
                order = np.argsort(-counts, kind="stable")
                row = {"checkpoint": os.path.basename(path), "bits": train_args["bits"],
                       "hidden": "x".join(map(str, train_args["hidden"])), "run": r["run"],
                       "library": LIBRARY[r["strategy"]], "instrument": r["model"], "species": r["species"],
                       "viral_share": round(r["kraken2"]["true_species_share"], 4), "reads": len(species),
                       "identified": int(counts.argmax() == truth),
                       "voted_species": names[order[0]], "voted_share": round(counts[order[0]] / len(species), 4),
                       "second_species": names[order[1]], "second_share": round(counts[order[1]] / len(species), 4),
                       "true_species_share": round(counts[truth] / len(species), 4),
                       "true_species_rank": int((counts > counts[truth]).sum()) + 1,
                       "viral_reads": int(viral[i].sum())}
                if viral[i].sum() >= 50:
                    inside = np.bincount(species[viral[i]], minlength=len(names))
                    top = np.argsort(-inside, kind="stable")
                    wrong = [k for k in top if k != truth][0]
                    row.update({"viral_reads_to_true_species": round(inside[truth] / viral[i].sum(), 4),
                                "viral_reads_top_species": names[top[0]],
                                "viral_reads_top_share": round(inside[top[0]] / viral[i].sum(), 4),
                                "viral_reads_top_wrong_species": names[wrong],
                                "viral_reads_top_wrong_share": round(inside[wrong] / viral[i].sum(), 4)})
                    outside = np.bincount(species[~viral[i]], minlength=len(names))
                    if outside.sum():
                        row.update({"other_reads_top_species": names[int(outside.argmax())],
                                    "other_reads_top_share": round(outside.max() / outside.sum(), 4)})
                saved = stored.get(path, {}).get(r["run"])
                if saved is not None:
                    same = saved["all"]["call_correct"] == bool(row["identified"]) and \
                        abs(saved["all"]["true_species_share"] - counts[truth] / len(species)) < 5e-4
                    if "viral_reads" in saved:
                        same = same and abs(saved["viral_reads"]["species_accuracy"]
                                            - inside[truth] / viral[i].sum()) < 5e-4
                    mismatches += not same
                    row["as_stored"] = int(same)
                rows.append(row)
        print(f"{path}: {sum(r['identified'] for r in rows if r['checkpoint'] == os.path.basename(path))} of "
              f"{len(runs)} runs identified; {mismatches} runs differ from {args.results}", flush=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    os.makedirs(os.path.dirname(os.path.abspath(args.votes_out)), exist_ok=True)
    with open(args.votes_out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", args.votes_out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results", default="results/real_reads.json")
    parser.add_argument("--out", required=True)
    parser.add_argument("--checkpoints", nargs="*", default=[])
    parser.add_argument("--votes_out", default="results/real_reads_votes.csv")
    parser.add_argument("--cropped", default="data/sra/cropped")
    parser.add_argument("--taxonomy", default="data/kraken2/taxonomy")
    parser.add_argument("--encoded_dir", default="data/encoded")
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    with open(args.results) as handle:
        result = json.load(handle)
    by_library(result, args.out)
    if args.checkpoints:
        votes(result, args)


if __name__ == "__main__":
    main()
