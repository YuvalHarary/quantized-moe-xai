#!/usr/bin/env python3
"""
Where on a genome does the evidence for its species sit?

The attributions of this work are per 5-mer of a read. Here they are laid back
onto the genome. A test genome is cut into overlapping error-free reads of 150
bases (one every --stride bases), each read is explained as everywhere else
(Shapley values of the log-probability of the true species along the true
path, src/explain.py), and the value of every 5-mer is shared equally among
the places where that 5-mer occurs in the read and spread over its five bases.
Averaged over the reads that cover a base, this gives an attribution per base
of the genome: positive where the sequence speaks for the species, negative
where it speaks against it.

The profile is computed for several networks of the same fold (bit widths and
seeds), so that the map of a quantized network can be compared with that of
the full-precision one, and both with the difference between two seeds.

  compute    python src/genome_map.py --accessions NC_035889.1 --checkpoints a.pt b.pt --out_dir results/genome_map
  summarize  python src/genome_map.py --summarize --out_dir results/genome_map --annotation_dir data/annotation

The summary writes
  profile_agreement.csv  correlation between the profiles of every two
                         networks, per genome (profiles averaged in windows
                         of --window bases)
  genes.csv              mean attribution per base of every annotated gene or
                         mature peptide (NCBI feature table of the accession),
                         relative to the mean over the genome
  windows.csv            the windowed profiles themselves, for plotting
"""

import argparse
import csv
import glob
import json
import os

import numpy as np

K = 5
READ = 150


def kmer_index(genome):
    """Index of the 5-mer starting at every position (-1 where it holds another letter)."""
    lookup = np.full(256, 4, dtype=np.int64)
    for code, base in enumerate("ACGT"):
        lookup[ord(base)] = code
    codes = lookup[np.frombuffer(genome.encode("ascii"), dtype=np.uint8)]
    index = np.zeros(len(genome) - K + 1, dtype=np.int64)
    bad = np.zeros(len(index), dtype=bool)
    for offset in range(K):
        window = codes[offset:len(codes) - K + 1 + offset]
        index = index * 4 + np.minimum(window, 3)
        bad |= window == 4
    index[bad] = -1
    return index


def compute(args):
    import torch
    from encode_reads import encode_sequences
    from explain import PathScorer, load_tree, shapley_read
    from reject_root import unpack_bits
    from tree import Dataset

    device = torch.device("cuda")
    with open(args.genome_manifest) as handle:
        manifest = {g["accession"]: g for g in csv.DictReader(handle)}
    os.makedirs(args.out_dir, exist_ok=True)
    data = None
    for path in args.checkpoints:
        saved = torch.load(path, map_location="cpu", weights_only=False)
        train_args = saved["args"]
        name = os.path.basename(path)[:-3].replace("gtype-family-species_", "")
        if data is None:
            data = Dataset(args.encoded_dir, args.genome_manifest, train_args["levels"], device)
        models, _ = load_tree(path, data, device)
        for accession in args.accessions:
            out = os.path.join(args.out_dir, f"{accession}__{name}.npz")
            if os.path.exists(out):
                continue
            row = manifest[accession]
            assert int(row["fold"]) == train_args["fold"], f"{accession} is not a test genome of {name}"
            with open(row["fasta_path"]) as handle:
                genome = "".join(line.strip() for line in handle if not line.startswith(">")).upper()
            index = kmer_index(genome)
            starts = [s for s in range(0, len(genome) - READ + 1, args.stride)
                      if (index[s:s + READ - K + 1] >= 0).all()]
            x_all = unpack_bits(torch.from_numpy(encode_sequences([genome[s:s + READ] for s in starts])).to(device))
            species = data.names["species"].index(row["species"])
            family = int(data.parent[2][species])
            labels = torch.tensor([int(data.parent[1][family]), family, species], device=device)
            scorer = PathScorer(data, models, labels)
            generator = torch.Generator(device=device).manual_seed(args.perm_seed)
            profile = np.zeros((len(genome), 3))
            coverage = np.zeros(len(genome))
            f_full = np.zeros((len(starts), 3), dtype=np.float32)
            f_empty = np.zeros(3, dtype=np.float32)
            for i, s in enumerate(starts):
                present = torch.nonzero(x_all[i] > 0).flatten()
                phi, full, empty = shapley_read(scorer, present, args.permutations, generator)
                value = np.zeros((4 ** K, 3))
                value[present.cpu().numpy()] = phi.double().cpu().numpy()
                kmers = index[s:s + READ - K + 1]
                share = value[kmers] / np.bincount(kmers, minlength=4 ** K)[kmers][:, None] / K
                for offset in range(K):
                    np.add.at(profile, np.arange(s + offset, s + offset + len(kmers)), share)
                coverage[s:s + READ] += 1
                f_full[i], f_empty = full.cpu().numpy(), empty.cpu().numpy()
            np.savez_compressed(out, profile=profile.astype(np.float32), coverage=coverage.astype(np.int32),
                                starts=np.array(starts, dtype=np.int32), f_full=f_full, f_empty=f_empty,
                                meta=json.dumps({"accession": accession, "species": row["species"], "family": row["family"],
                                                 "length": len(genome), "network": name, "bits": train_args["bits"],
                                                 "seed": train_args["seed"], "fold": train_args["fold"],
                                                 "hidden": train_args["hidden"], "stride": args.stride,
                                                 "permutations": args.permutations, "levels": data.levels}))
            print(f"{accession} {name}: {len(starts)} reads, mean log-probability of the true species "
                  f"{float(f_full.sum(1).mean()):.3f}", flush=True)


def features(path):
    """Genes of an NCBI feature table: (name, kind, [(start, end)], strand), 1-based inclusive."""
    found, current = [], None
    with open(path) as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if line.startswith(">") or not line.strip():
                continue
            if parts[0] and parts[1]:
                a, b = (int(v.lstrip("<>")) for v in parts[:2])
                if len(parts) > 2 and parts[2]:
                    current = {"kind": parts[2], "spans": [], "strand": "+" if a <= b else "-", "name": ""}
                    found.append(current)
                current["spans"].append((min(a, b), max(a, b)))
            elif current is not None and len(parts) >= 5 and parts[3] in ("product", "gene") and not current["name"]:
                current["name"] = parts[4]
    wanted = [f for f in found if f["kind"] in ("CDS", "mat_peptide") and f["name"]]
    return wanted


def spearman(a, b):
    from analyse_attribution import spearman as rho
    return rho(np.asarray(a, dtype=float), np.asarray(b, dtype=float))


def summarize(args):
    by_genome = {}
    for path in sorted(glob.glob(os.path.join(args.out_dir, "*__*.npz"))):
        saved = np.load(path, allow_pickle=False)
        meta = json.loads(str(saved["meta"]))
        per_base = saved["profile"].astype(np.float64) / np.maximum(saved["coverage"], 1)[:, None]
        # Log-probability of the true species, per read, with the start of the read.
        by_genome.setdefault(meta["accession"], {})[meta["network"]] = (meta, per_base, saved["starts"], saved["f_full"].sum(1))

    agreement, genes, windows = [], [], []
    for accession, networks in by_genome.items():
        any_meta = next(iter(networks.values()))[0]
        length = any_meta["length"]
        edges = np.arange(0, length, args.window)
        binned = {}
        for name, (meta, per_base, starts, logp) in networks.items():
            leaf = per_base.sum(1)
            binned[name] = np.array([leaf[e:e + args.window].mean() for e in edges])
            for e, value in zip(edges, binned[name]):
                windows.append({"accession": accession, "species": meta["species"], "network": name, "bits": meta["bits"],
                                "seed": meta["seed"], "window_start": int(e) + 1, "attribution_per_base": float(value)})
        names = sorted(networks)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                ma, mb = networks[a][0], networks[b][0]
                la, lb = networks[a][1].sum(1), networks[b][1].sum(1)
                agreement.append({"accession": accession, "species": ma["species"], "length": length,
                                  "network_a": a, "network_b": b, "bits_a": ma["bits"], "bits_b": mb["bits"],
                                  "same_seed": int(ma["seed"] == mb["seed"]),
                                  "pearson_windows": float(np.corrcoef(binned[a], binned[b])[0, 1]),
                                  "spearman_windows": spearman(binned[a], binned[b]),
                                  "pearson_per_base": float(np.corrcoef(la, lb)[0, 1]),
                                  # Are the same reads easy for both networks?
                                  "spearman_read_log_probability": spearman(networks[a][3], networks[b][3]),
                                  "reads": len(networks[a][3]),
                                  "mean_probability_a": float(np.exp(networks[a][3]).mean()),
                                  "mean_probability_b": float(np.exp(networks[b][3]).mean())})
        annotation = os.path.join(args.annotation_dir, accession + ".ft")
        if os.path.exists(annotation):
            for feature in features(annotation):
                mask = np.zeros(length, dtype=bool)
                for start, end in feature["spans"]:
                    mask[start - 1:end] = True
                for name, (meta, per_base, starts, logp) in networks.items():
                    leaf = per_base.sum(1)
                    inside = mask[np.minimum(starts + READ // 2, length - 1)]       # reads centred in the feature
                    genes.append({"accession": accession, "species": meta["species"], "network": name, "bits": meta["bits"],
                                  "seed": meta["seed"], "feature": feature["name"], "kind": feature["kind"],
                                  "start": min(s for s, _ in feature["spans"]), "end": max(e for _, e in feature["spans"]),
                                  "bases": int(mask.sum()), "attribution_per_base": float(leaf[mask].mean()),
                                  "genome_mean": float(leaf.mean()),
                                  "mean_probability_of_reads": float(np.exp(logp[inside]).mean()) if inside.any() else float("nan"),
                                  "mean_probability_genome": float(np.exp(logp).mean()),
                                  "relative_to_genome": float(leaf[mask].mean() / leaf.mean()) if leaf.mean() else float("nan")})
    for file_name, rows in (("profile_agreement.csv", agreement), ("genes.csv", genes), ("windows.csv", windows)):
        if rows:
            with open(os.path.join(args.out_dir, file_name), "w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
    print(f"{len(by_genome)} genomes, {len(agreement)} pairs of networks, {len(genes)} gene rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--accessions", nargs="+", default=[])
    parser.add_argument("--checkpoints", nargs="+", default=[])
    parser.add_argument("--encoded_dir", default="data/encoded")
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--permutations", type=int, default=128)
    parser.add_argument("--perm_seed", type=int, default=0)
    parser.add_argument("--out_dir", default="results/genome_map")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--annotation_dir", default="data/annotation")
    parser.add_argument("--window", type=int, default=100)
    args = parser.parse_args()
    if args.summarize:
        summarize(args)
    else:
        compute(args)


if __name__ == "__main__":
    main()
