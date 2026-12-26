#!/usr/bin/env python3
"""
The viral reads of the public sequencing runs, defined by alignment instead of by Kraken2.

src/real_reads.py takes as the viral reads of a run the reads that Kraken2 assigns to the labeled species, so the
read set on which the trees are scored is defined by the method they are compared with. This script defines the set
without Kraken2 and reports again every figure that depended on it.

Reference of a run: all genomes of its labeled species in the genome manifest, from every fold. The reads are the
cropped reads that src/real_reads.py wrote and classified (data/sra/cropped/<run>.fa: the first 150 bases, shorter
reads dropped). They are aligned to the reference with bwa mem as single reads. A read is viral when its best
alignment (the primary record of bwa mem) satisfies both conditions:

  coverage   aligned read bases (CIGAR M and I) / 150
  identity   matching bases / alignment columns = 1 - NM / (M + I + D)

  alignment_80_80   coverage >= 80% (120 bases) and identity >= 80%     primary definition
  alignment_90_90   coverage >= 90% (135 bases) and identity >= 90%     sensitivity definition

The default bwa mem options are -k 15 -B 2 (seed length 15, mismatch penalty 2; all others default). With the default
penalty of 4, an alignment at 80% identity scores zero, bwa mem clips it and does not report it, and the 80% threshold
could not be reached; with a penalty of 2 the two thresholds above decide, not the scoring of the aligner.
--bwa_options "" runs bwa mem with its defaults (use another --work and --out).

For the Kraken2 definition (as a check against results/real_reads.json) and for both alignment definitions the script
reports

  per run       reads used, viral reads and their share; for the alignment definitions the reads in both sets, in the
                alignment set only and in the Kraken2 set only (and whether the alignment of such a read is too
                short, too divergent or absent), and the share of the alignment set that Kraken2 assigns to the
                labeled species
  groups        runs with detectable virus (at least 50 viral reads), with at least 10% viral reads and with less,
                and the runs that change group against the Kraken2 definition
  per tree      mean over the detectable runs of the per-read species accuracy on the viral reads (the "Sequenced"
                column of the table of the paper, averaged as in src/real_reads.py), the simulated accuracy on the
                species of the same runs (src/real_matched_simulated.py), and the runs identified in each group by
                the vote of all reads and of the confident reads. The votes do not depend on the read set; only the
                groups do. With a reject root (src/reject_root.py): the mean share of viral and of other reads that
                it rejects.
  Kraken2       the same run counts, and its per-read accuracy on the alignment-defined reads

The per-read predictions are not stored by src/real_reads.py; the trees classify the reads again (on the CPU by
default) and the votes and the accuracy on the Kraken2-defined reads are checked against results/real_reads.json.

With --attributions, the sequenced reads explained by src/real_explain.py (16 Kraken2-defined reads per run) are
counted under each alignment definition, and the agreement of explanations between precisions
(src/agreement_models.py: difference from the retraining baseline, same bootstrap) is computed again on the reads
that are viral by alignment.

    python src/real_reads_aligned.py --attributions results/attribution_real \
        --out results/real_reads_aligned.json --csv results/real_reads_aligned.csv
"""

import argparse
import csv
import itertools
import json
import os
import re
import shlex
import subprocess

import numpy as np

LENGTH = 150
MIN_VIRAL_READS = 50          # a run with fewer viral reads holds no detectable virus (src/real_reads.py)
ABUNDANT = 0.10               # share of viral reads that separates the two groups of the paper
DEFINITIONS = {"alignment_80_80": (80, 80), "alignment_90_90": (90, 90)}     # coverage %, identity %
CIGAR = re.compile(r"(\d+)([MIDNSHP=X])")


# ---------------------------------------------------------------- the read sets

def kraken2_reads(run, truth, reads, cropped, parent, rank, species_of):
    """Reads that Kraken2 assigns to the species `truth` (at the species or below), as in src/real_reads.py."""
    from kraken2_baseline import lineage
    hit = np.zeros(reads, dtype=bool)
    with open(os.path.join(cropped, run + ".k2")) as handle:
        for line in handle:
            status, name, taxid = line.split("\t")[:3]
            if status != "C":
                continue
            taxid = int(taxid)
            if taxid not in species_of:
                species_of[taxid] = next((t for t in lineage(taxid, parent) if rank.get(t) == "species"), None)
            hit[int(name)] = species_of[taxid] == truth
    return hit


def build_reference(species, genomes, work):
    """One FASTA file with all genomes of a species, indexed for bwa. Returns its path."""
    path = os.path.join(work, re.sub(r"[^A-Za-z0-9]+", "_", species) + ".fa")
    if not os.path.exists(path + ".bwt"):
        with open(path, "w") as out:
            for genome in genomes:
                with open(genome["fasta_path"]) as handle:
                    text = handle.read()
                out.write(text if text.endswith("\n") else text + "\n")
        subprocess.run(["bwa", "index", path], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return path


def align(run, reference, reads, cropped, work, options, threads):
    """Best alignment of every read of a run: aligned read bases, alignment columns and edit distance (zero for a
    read without alignment). Kept in <work>/<run>.npz, so that a second call does not align again."""
    saved = os.path.join(work, run + ".npz")
    if os.path.exists(saved):
        with np.load(saved) as stored:
            if str(stored["options"]) == " ".join(options) and len(stored["aligned"]) == reads:
                return stored["aligned"], stored["columns"], stored["edits"]
    aligned, columns, edits = (np.zeros(reads, dtype=np.int32) for _ in range(3))
    # -K fixes the batch size, so the output does not depend on the number of threads.
    command = ["bwa", "mem", "-t", str(threads), "-K", "100000000", *options, reference,
               os.path.join(cropped, run + ".fa")]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    for line in process.stdout:
        if line.startswith("@"):
            continue
        fields = line.rstrip("\n").split("\t")
        flag = int(fields[1])
        if flag & 0x904:                      # no alignment, or a secondary or supplementary record
            continue
        counts = {"M": 0, "I": 0, "D": 0}
        for length, operation in CIGAR.findall(fields[5]):
            if operation in counts:
                counts[operation] += int(length)
        number = int(fields[0])
        aligned[number] = counts["M"] + counts["I"]
        columns[number] = counts["M"] + counts["I"] + counts["D"]
        edits[number] = next(int(tag[5:]) for tag in fields[11:] if tag.startswith("NM:i:"))
    if process.wait() != 0:
        raise RuntimeError(f"bwa mem failed on {run}")
    np.savez_compressed(saved, aligned=aligned, columns=columns, edits=edits, options=" ".join(options))
    return aligned, columns, edits


def viral_by_alignment(aligned, columns, edits, coverage, identity):
    """Integer arithmetic, so that a read exactly on a threshold is kept."""
    return (columns > 0) & (100 * aligned >= coverage * LENGTH) & (100 * (columns - edits) >= identity * columns)


# ---------------------------------------------------------------- agreement of explanations

def agreement_difference(A, B, rho_aa, rho_ab, keep, draws):
    """Mean agreement of a model of the first precision with a model of the second (different seeds) minus the mean
    agreement of two models of the first precision, on the reads `keep`, with the intervals of
    src/agreement_models.py: bootstrap over the runs, over the models, and over both."""
    seeds_a = np.array([r["meta"]["seed"] for r in A])
    seeds_b = np.array([r["meta"]["seed"] for r in B])
    clusters, cluster_of = np.unique(A[0]["cluster"][keep], return_inverse=True)
    nc, na, nb = len(clusters), len(A), len(B)

    def sums(rho):
        rho = rho[keep]
        valid = ~np.isnan(rho)
        return (np.bincount(cluster_of[valid], weights=rho[valid], minlength=nc),
                np.bincount(cluster_of[valid], minlength=nc).astype(float))

    SA, CA = np.zeros((na, na, nc)), np.zeros((na, na, nc))
    SX, CX = np.zeros((na, nb, nc)), np.zeros((na, nb, nc))
    for i, j in itertools.combinations(range(na), 2):
        SA[i, j], CA[i, j] = sums(rho_aa[i, j])
        SA[j, i], CA[j, i] = SA[i, j], CA[i, j]
    for i in range(na):
        for j in range(nb):
            if seeds_a[i] != seeds_b[j]:
                SX[i, j], CX[i, j] = sums(rho_ab[i, j])

    def statistic(w, ia, ib):
        pa = (SA @ w) / np.maximum(CA @ w, 1e-12)
        px = (SX @ w) / np.maximum(CX @ w, 1e-12)
        valid_a = (ia[:, None] != ia[None, :]) & (CA[np.ix_(ia, ia)].sum(2) > 0)
        base = pa[np.ix_(ia, ia)][valid_a].mean()
        valid_x = (seeds_a[ia][:, None] != seeds_b[ib][None, :]) & (CX[np.ix_(ia, ib)].sum(2) > 0)
        return px[np.ix_(ia, ib)][valid_x].mean() - base, base

    ones, ia0, ib0 = np.ones(nc), np.arange(na), np.arange(nb)
    point, base = statistic(ones, ia0, ib0)
    rng = np.random.default_rng(0)
    sampled = {"clusters": [], "models": [], "both": []}
    for _ in range(draws):
        w = np.bincount(rng.integers(nc, size=nc), minlength=nc).astype(float)
        ia, ib = rng.integers(na, size=na), rng.integers(nb, size=nb)
        if len(set(ia)) > 1:
            sampled["models"].append(statistic(ones, ia, ib)[0])
            sampled["both"].append(statistic(w, ia, ib)[0])
        sampled["clusters"].append(statistic(w, ia0, ib0)[0])
    row = {"bits_a": A[0]["meta"]["bits"], "bits_b": B[0]["meta"]["bits"], "models_a": na, "models_b": nb,
           "reads": int(keep.sum()), "runs": nc, "baseline": float(base), "difference": float(point)}
    for key, values in sampled.items():
        low, high = np.nanpercentile(values, [2.5, 97.5])
        row[f"{key}_low"], row[f"{key}_high"] = float(low), float(high)
    return row


def explained_reads(directory, run_index, sets, draws):
    """The reads explained by src/real_explain.py under each definition, and the agreement on those reads."""
    from agreement_models import load, pair_rho
    paths = [os.path.join(directory, name) for name in sorted(os.listdir(directory)) if name.endswith(".npz")]
    records = [r for r in map(load, paths) if r["meta"]["perm_seed"] == 0]
    by_bits = {}
    for r in sorted(records, key=lambda r: r["meta"]["seed"]):
        by_bits.setdefault(r["meta"]["bits"], []).append(r)
    with np.load(paths[0]) as stored:
        runs, numbers = stored["run"].astype(str), stored["read_in_run"]
    for path in paths:                        # the same reads in every record, as src/real_explain.py chooses them
        with np.load(path) as stored:
            assert np.array_equal(stored["run"].astype(str), runs) and np.array_equal(stored["read_in_run"], numbers), path
    out = {"reads": len(runs), "runs": len(set(runs)), "definitions": {}}

    A = by_bits[32]
    rho_aa = {(i, j): pair_rho(A[i], A[j]) for i, j in itertools.combinations(range(len(A)), 2)}
    rho_ab = {bits: {(i, j): pair_rho(A[i], B[j]) for i in range(len(A)) for j in range(len(B))
                     if A[i]["meta"]["seed"] != B[j]["meta"]["seed"]}
              for bits, B in by_bits.items() if bits != 32}
    for name, viral in sets.items():
        keep = np.array([viral[run_index[run]][number] for run, number in zip(runs, numbers)])
        per_run = {run: int(keep[runs == run].sum()) for run in sorted(set(runs))}
        entry = {"reads_viral": int(keep.sum()), "runs_with_reads": int(sum(v > 0 for v in per_run.values())),
                 "reads_viral_per_run": per_run, "agreement": []}
        for bits in sorted(rho_ab, reverse=True):
            entry["agreement"].append(agreement_difference(A, by_bits[bits], rho_aa, rho_ab[bits], keep, draws))
        out["definitions"][name] = entry
    return out


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results", default="results/real_reads.json")
    parser.add_argument("--checkpoints", nargs="*", default=None,
                        help="default: the checkpoints of --results")
    parser.add_argument("--cropped", default="data/sra/cropped")
    parser.add_argument("--work", default="data/sra/aligned", help="references, indexes and alignments per run")
    parser.add_argument("--bwa_options", default="-k 15 -B 2")
    parser.add_argument("--taxonomy", default="data/kraken2/taxonomy")
    parser.add_argument("--encoded_dir", default="data/encoded")
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--attributions", default=None, help="directory of src/real_explain.py records")
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument("--confidence", type=float, default=None, help="default: that of --results")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default="results/real_reads_aligned.json")
    parser.add_argument("--csv", default="results/real_reads_aligned.csv")
    args = parser.parse_args()

    import torch
    from explain import load_tree
    from encode_reads import encode_sequences
    from kraken2_baseline import load_taxonomy
    from real_matched_simulated import SIMULATED, simulated
    from reject_root import classify, load_reject_root
    from tree import Dataset

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    options = shlex.split(args.bwa_options)
    with open(args.results) as handle:
        stored = json.load(handle)
    runs = stored["runs"]
    run_index = {r["run"]: i for i, r in enumerate(runs)}
    confidence = args.confidence if args.confidence is not None else stored["confidence"]
    checkpoints = args.checkpoints or [t["summary"]["checkpoint"] for t in stored["trees"]]
    stored_trees = {t["summary"]["checkpoint"]: {p["run"]: p for p in t["per_run"]} for t in stored["trees"]}
    with open(args.genome_manifest) as handle:
        genomes = list(csv.DictReader(handle))
    species_taxid = {g["species"]: int(g["species_tax_id"]) for g in genomes}
    parent, rank = load_taxonomy(args.taxonomy)
    os.makedirs(args.work, exist_ok=True)
    version = next(line.split()[1] for line in subprocess.run(["bwa"], capture_output=True, text=True).stderr.split("\n")
                   if line.startswith("Version"))

    # ---- the three read sets of every run ----
    names = ["kraken2"] + list(DEFINITIONS)
    sets = {name: [] for name in names}
    packed, species_of, run_rows = [], {}, []
    for r in runs:
        with open(os.path.join(args.cropped, r["run"] + ".fa")) as handle:
            reads = [line.strip() for line in handle if not line.startswith(">")]
        assert len(reads) == r["reads_used"], f"{r['run']}: {len(reads)} reads, {r['reads_used']} in {args.results}"
        packed.append(encode_sequences(reads))
        hit = kraken2_reads(r["run"], species_taxid[r["species"]], len(reads), args.cropped, parent, rank, species_of)
        assert abs(hit.mean() - r["kraken2"]["true_species_share"]) < 1e-9, \
            f"{r['run']}: the Kraken2 assignment on disk is not that of {args.results}"
        sets["kraken2"].append(hit)
        own = [g for g in genomes if g["species"] == r["species"]]
        reference = build_reference(r["species"], own, args.work)
        aligned, columns, edits = align(r["run"], reference, len(reads), args.cropped, args.work, options, args.threads)
        row = {"run": r["run"], "species": r["species"], "family": r["family"], "library": r["strategy"],
               "instrument": r["model"], "reads_used": len(reads), "reference_genomes": len(own),
               "reference_bases": sum(int(g["length"]) for g in own), "reads_with_alignment": int((columns > 0).sum()),
               "kraken2_reads": int(hit.sum()), "kraken2_share": float(hit.mean())}
        for name, (coverage, identity) in DEFINITIONS.items():
            viral = viral_by_alignment(aligned, columns, edits, coverage, identity)
            covered = 100 * aligned >= coverage * LENGTH
            sets[name].append(viral)
            row.update({f"{name}_reads": int(viral.sum()), f"{name}_share": float(viral.mean()),
                        f"{name}_both": int((viral & hit).sum()), f"{name}_only_alignment": int((viral & ~hit).sum()),
                        f"{name}_only_kraken2": int((hit & ~viral).sum()),
                        # Why a read of the Kraken2 set is not in the alignment set: its alignment is too short,
                        # long enough but below the identity threshold, or absent.
                        f"{name}_only_kraken2_short": int((hit & ~viral & (columns > 0) & ~covered).sum()),
                        f"{name}_only_kraken2_divergent": int((hit & ~viral & covered).sum()),
                        f"{name}_only_kraken2_unaligned": int((hit & (columns == 0)).sum()),
                        f"{name}_kraken2_accuracy": float(hit[viral].mean()) if viral.any() else None})
        run_rows.append(row)
        print("  ".join(f"{k}={v}" for k, v in row.items() if k not in ("species", "family", "instrument")), flush=True)

    def group_of(name, i):
        viral = sets[name][i]
        if viral.sum() < MIN_VIRAL_READS:
            return "no detectable virus"
        return "at least 10% viral" if viral.mean() >= ABUNDANT else "below 10% viral"

    groups = {name: [group_of(name, i) for i in range(len(runs))] for name in names}
    for i, row in enumerate(run_rows):
        for name in names:
            row[f"{name}_group"] = groups[name][i]
        row["kraken2_vote"] = int(runs[i]["kraken2"]["call_correct"])

    # ---- the trees on every read ----
    data, tree_rows = None, []
    for path in checkpoints:
        train_args = torch.load(path, map_location="cpu", weights_only=False)["args"]
        if data is None:
            data = Dataset(args.encoded_dir, args.genome_manifest, train_args["levels"], device)
            shifts = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)
            species_index = {name: i for i, name in enumerate(data.names["species"])}
            family_index = {name: i for i, name in enumerate(data.names["family"])}
        models, _ = load_tree(path, data, device)
        reject_root = load_reject_root(path, device)
        label = f"{'x'.join(map(str, train_args['hidden']))}_b{train_args['bits']}"
        if any(f"{label}_vote_all" in row for row in run_rows):      # several models of one size and precision
            label += f"_s{train_args.get('seed', len(tree_rows))}"
        per_run, differ = [], 0
        with torch.no_grad():
            for i, r in enumerate(runs):
                bits = (torch.from_numpy(packed[i]).to(device).unsqueeze(-1) >> shifts) & 1
                x = bits.reshape(len(packed[i]), -1).float() * 2 - 1
                species, family, prob = (t.cpu().numpy() for t in classify(models, data, x)[:3])
                rejected = classify(models, data, x, reject_root)[3].cpu().numpy() if reject_root is not None else None
                truth, truth_family = species_index[r["species"]], family_index[r["family"]]
                counts = np.bincount(species, minlength=len(species_index))
                sure = prob >= confidence
                sure_counts = np.bincount(species[sure], minlength=len(species_index))
                entry = {"run": r["run"], "vote_all": bool(counts.argmax() == truth),
                         "vote_confident": bool(sure.any() and sure_counts.argmax() == truth)}
                for name in names:
                    viral = sets[name][i]
                    if viral.sum() >= MIN_VIRAL_READS:
                        entry[name] = {"species_accuracy": float((species[viral] == truth).mean()),
                                       "family_accuracy": float((family[viral] == truth_family).mean()),
                                       "median_path_probability": float(np.median(prob[viral])),
                                       "other_reads_median_path_probability":
                                           float(np.median(prob[~viral])) if (~viral).any() else None}
                        if rejected is not None:
                            entry[name]["viral_reads_rejected"] = float(rejected[viral].mean())
                            entry[name]["other_reads_rejected"] = \
                                float(rejected[~viral].mean()) if (~viral).any() else None
                saved = stored_trees.get(path, {}).get(r["run"])
                if saved is not None:
                    same = saved["all"]["call_correct"] == entry["vote_all"] and \
                        saved["confident"]["call_correct"] == entry["vote_confident"] and \
                        ("viral_reads" in saved) == ("kraken2" in entry)
                    if same and "kraken2" in entry:
                        same = abs(saved["viral_reads"]["species_accuracy"] - entry["kraken2"]["species_accuracy"]) < 5e-4
                    differ += not same
                per_run.append(entry)
                run_rows[i][f"{label}_vote_all"] = int(entry["vote_all"])
                run_rows[i][f"{label}_vote_confident"] = int(entry["vote_confident"])
                for name in names:
                    run_rows[i][f"{label}_accuracy_{name}"] = entry[name]["species_accuracy"] if name in entry else None
        print(f"{path}: {differ} of {len(runs)} runs differ from {args.results}", flush=True)
        tree_rows.append({"checkpoint": path, "bits": train_args["bits"], "hidden": train_args["hidden"],
                          "runs_differing_from_stored_results": differ, "per_run": per_run})

    # ---- summaries by definition ----
    tables = {hidden: simulated(path) for hidden, path in SIMULATED.items() if os.path.exists(path)}
    # the on-chip tree mixes sizes and precisions: its simulated accuracies are those of its own evaluation
    onchip_table = "results/eval_c96/analysis_f0/disparity.csv"
    onchip = simulated(onchip_table).get(2) if os.path.exists(onchip_table) else None
    mean = lambda values: float(np.mean(values)) if len(values) else None
    summary = {}
    for name in names:
        group = groups[name]
        inside = {g: [i for i in range(len(runs)) if group[i] == g]
                  for g in ("at least 10% viral", "below 10% viral", "no detectable virus")}
        detectable = inside["at least 10% viral"] + inside["below 10% viral"]
        block = {"runs_detectable": len(detectable),
                 "runs": {g: [runs[i]["run"] for i in members] for g, members in inside.items()},
                 "moved_from_kraken2_definition": [
                     {"run": runs[i]["run"], "species": runs[i]["species"], "library": runs[i]["strategy"],
                      "kraken2": groups["kraken2"][i], name: group[i],
                      "kraken2_reads": int(sets["kraken2"][i].sum()), "kraken2_share": float(sets["kraken2"][i].mean()),
                      f"{name}_reads": int(sets[name][i].sum()), f"{name}_share": float(sets[name][i].mean())}
                     for i in range(len(runs)) if group[i] != groups["kraken2"][i]],
                 "kraken2": {"read_accuracy": mean([float(sets["kraken2"][i][sets[name][i]].mean()) for i in detectable]),
                             "runs_correct": {g: int(sum(runs[i]["kraken2"]["call_correct"] for i in members))
                                              for g, members in inside.items()}},
                 "trees": []}
        for tree in tree_rows:
            rows = tree["per_run"]
            hidden, bits = tuple(tree["hidden"]), tree["bits"]
            sim = onchip if "_c96" in os.path.basename(tree["checkpoint"]) else tables.get(hidden, {}).get(bits)
            entry = {"checkpoint": tree["checkpoint"], "bits": bits, "hidden": list(hidden),
                     "viral_species_accuracy": mean([rows[i][name]["species_accuracy"] for i in detectable]),
                     "viral_family_accuracy": mean([rows[i][name]["family_accuracy"] for i in detectable]),
                     "simulated_same_species": mean([sim[runs[i]["species"]][0] for i in detectable]) if sim else None,
                     "runs_correct": {g: {"runs": len(members), "all": int(sum(rows[i]["vote_all"] for i in members)),
                                          "confident": int(sum(rows[i]["vote_confident"] for i in members))}
                                      for g, members in inside.items()}}
            if detectable and "viral_reads_rejected" in rows[detectable[0]][name]:
                entry["reject_root"] = {
                    "viral_reads_rejected": mean([rows[i][name]["viral_reads_rejected"] for i in detectable]),
                    "other_reads_rejected": mean([rows[i][name]["other_reads_rejected"] for i in detectable
                                                  if rows[i][name]["other_reads_rejected"] is not None])}
            block["trees"].append(entry)
        summary[name] = block
        print(f"\n{name}: {len(detectable)} runs with detectable virus, {len(inside['at least 10% viral'])} with at "
              f"least 10% viral reads, {len(inside['below 10% viral'])} with less; "
              f"{len(block['moved_from_kraken2_definition'])} runs change group")
        for moved in block["moved_from_kraken2_definition"]:
            print("   ", moved)
        for entry in block["trees"]:
            a, b = entry["runs_correct"]["at least 10% viral"], entry["runs_correct"]["below 10% viral"]
            print(f"  {'x'.join(map(str, entry['hidden'])):>9} {entry['bits']:>2} bit  reads correct "
                  f"{100 * entry['viral_species_accuracy']:5.1f}%  runs {a['all']} ({a['confident']}) of {a['runs']}, "
                  f"{b['all']} ({b['confident']}) of {b['runs']}")
        k = block["kraken2"]
        print(f"  Kraken2            reads correct {100 * k['read_accuracy']:5.1f}%  runs "
              f"{k['runs_correct']['at least 10% viral']} of {len(inside['at least 10% viral'])}, "
              f"{k['runs_correct']['below 10% viral']} of {len(inside['below 10% viral'])}", flush=True)

    result = {"aligner": {"program": "bwa mem", "version": version,
                          "command": "bwa mem -t <threads> -K 100000000 " + " ".join(options) + " <reference> <reads>",
                          "reference": "all genomes of the labeled species in the genome manifest (every fold)",
                          "read_length": LENGTH,
                          "definitions": {name: {"min_coverage_percent": c, "min_identity_percent": i}
                                          for name, (c, i) in DEFINITIONS.items()}},
              "min_viral_reads": MIN_VIRAL_READS, "abundant_share": ABUNDANT, "confidence": confidence,
              "runs": run_rows, "summary": summary, "trees": tree_rows}
    if args.attributions:
        result["explained_reads"] = explained_reads(args.attributions, run_index, sets, args.draws)
        for name, entry in result["explained_reads"]["definitions"].items():
            print(f"\nexplained reads, {name}: {entry['reads_viral']} of {result['explained_reads']['reads']} reads, "
                  f"{entry['runs_with_reads']} runs")
            for row in entry["agreement"]:
                print(f"  32 against {row['bits_b']:>2} bit: baseline {row['baseline']:.3f}, difference "
                      f"{row['difference']:+.3f} ({row['both_low']:+.3f} to {row['both_high']:+.3f})")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(result, handle, indent=1)
    fields = list(dict.fromkeys(key for row in run_rows for key in row))
    with open(args.csv, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in run_rows:
            writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    print("wrote", args.out, "and", args.csv)


if __name__ == "__main__":
    main()
