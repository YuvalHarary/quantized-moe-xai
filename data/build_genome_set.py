#!/usr/bin/env python3
"""
Turn the NCBI survey into the genome set of the expanded taxonomy.

Three stages, each restartable:

  select   choose species and rank candidate isolates    -> data/manifests/candidates_ranked.csv
  fetch    download the candidates' FASTA records         -> data/genomes/<accession>.fasta
  finalize quality-filter, keep the best isolates,
           assign cross-validation folds                  -> data/manifests/genome_manifest.csv

Selection rules (all deterministic):
  * a species must carry an ICTV binomial name, sit in a non-segmented family
    and have a reference genome of at least --min_length bases;
  * a genome must be complete, within 10% of the species' RefSeq length, and
    its sequence must occur under one species only (a sequence filed under two
    species is dropped from both);
  * isolates are spread over collection year and country before a second
    isolate is taken from the same year and country;
  * a species needs at least --min_isolates usable genomes; at most
    --max_isolates are kept;
  * at most --species_per_family species per family, those with human-host
    records first, then by the number of complete genomes available;
  * a family needs at least two selected species.

Folds are assigned per isolate, round-robin within a species, so every fold
holds whole genomes and a species with five isolates has one in every fold.
"""

import argparse
import collections
import csv
import glob
import hashlib
import json
import os
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


def load_survey(survey_dir):
    """Read every shard of the survey."""
    species, candidates = [], []
    for path in sorted(glob.glob(os.path.join(survey_dir, "**", "species_survey.csv"), recursive=True)):
        with open(path) as handle:
            species.extend(csv.DictReader(handle))
    for path in sorted(glob.glob(os.path.join(survey_dir, "**", "candidates.jsonl"), recursive=True)):
        with open(path) as handle:
            candidates.extend(json.loads(line) for line in handle if line.strip())
    return species, candidates


def year_of(date):
    return date[:4] if date and date[:4].isdigit() else "unknown"


def stage_select(args):
    species_rows, candidates = load_survey(args.survey_dir)
    by_species = collections.defaultdict(list)
    for cand in candidates:
        by_species[str(cand["species_tax_id"])].append(cand)

    # A sequence filed under more than one species is ambiguous: drop it everywhere.
    hash_species = collections.defaultdict(set)
    for cand in candidates:
        if cand["sequence_hash"]:
            hash_species[(cand["sequence_hash"], cand["length"])].add(str(cand["species_tax_id"]))
    ambiguous = {key for key, owners in hash_species.items() if len(owners) > 1}

    eligible = []
    reasons = collections.Counter()
    for row in species_rows:
        sid = str(row["species_tax_id"])
        if row["segmented_family"] == "1" or int(row["refseq_segments"] or 0) > 0:
            reasons["segmented"] += 1
            continue
        if not row["genus"] or not row["family"] or not row["order"]:
            reasons["no genus/family/order (not an ICTV species)"] += 1
            continue
        # ICTV species names are binomial: the genus followed by one epithet.
        words = row["species"].split()
        if len(words) != 2 or words[0] != row["genus"] or words[1].endswith("."):
            reasons["name is not an ICTV binomial"] += 1
            continue
        if int(row["refseq_length_min"]) < args.min_length:
            reasons[f"reference shorter than {args.min_length} bases"] += 1
            continue
        if not row["status"].startswith("ok"):
            reasons["survey query failed"] += 1
            continue
        lo = 0.9 * int(row["refseq_length_min"])
        hi = 1.1 * int(row["refseq_length_max"])
        seen, usable = set(), []
        for cand in by_species.get(sid, []):
            key = (cand["sequence_hash"], cand["length"])
            if cand["segment"] or not cand["length"] or not (lo <= cand["length"] <= hi):
                continue
            if key in ambiguous or key in seen:
                continue
            seen.add(key)
            usable.append(cand)
        if len(usable) < args.min_isolates:
            reasons[f"fewer than {args.min_isolates} usable genomes"] += 1
            continue

        # Spread isolates over (year, country) groups, deterministically.
        rng = random.Random(int(sid))
        groups = collections.defaultdict(list)
        for cand in sorted(usable, key=lambda c: c["accession"]):
            groups[(year_of(cand["collection_date"]), cand["country"] or "unknown")].append(cand)
        keys = sorted(groups)
        rng.shuffle(keys)
        for key in keys:
            rng.shuffle(groups[key])
        ranked = []
        while len(ranked) < args.max_isolates + args.spares and any(groups[k] for k in keys):
            for key in keys:
                if groups[key] and len(ranked) < args.max_isolates + args.spares:
                    ranked.append(groups[key].pop())
        eligible.append({"row": row, "ranked": ranked, "usable": len(usable),
                         "human": int(row["human_host_candidates"] or 0),
                         "total": int(row["complete_genomes"] or 0)})

    # Cap species per family, then require two species per family.
    by_family = collections.defaultdict(list)
    for entry in eligible:
        by_family[entry["row"]["family"]].append(entry)
    chosen = []
    for family, entries in sorted(by_family.items()):
        entries.sort(key=lambda e: (-(e["human"] > 0), -e["total"], e["row"]["species"]))
        kept = entries[:args.species_per_family]
        reasons["over the per-family cap"] += len(entries) - len(kept)
        if len(kept) < 2:
            reasons["family with a single species"] += len(kept)
            continue
        chosen.extend(kept)

    os.makedirs(os.path.dirname(args.ranked_csv), exist_ok=True)
    with open(args.ranked_csv, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["order", "family", "genus", "species", "species_tax_id", "moltype",
                         "rank", "accession", "length", "isolate", "collection_date",
                         "country", "host", "source", "sequence_hash"])
        for entry in chosen:
            row = entry["row"]
            for rank, cand in enumerate(entry["ranked"]):
                writer.writerow([row["order"], row["family"], row["genus"], row["species"],
                                 row["species_tax_id"], row["moltype"], rank, cand["accession"],
                                 cand["length"], cand["isolate"], cand["collection_date"],
                                 cand["country"], cand["host"], cand["source"],
                                 cand["sequence_hash"]])

    families = collections.Counter(e["row"]["family"] for e in chosen)
    orders = {e["row"]["order"] for e in chosen}
    genera = {e["row"]["genus"] for e in chosen}
    print(f"surveyed species: {len(species_rows)}; eligible: {len(eligible)}; selected: {len(chosen)}")
    print(f"orders: {len(orders)}; families: {len(families)}; genera: {len(genera)}")
    print(f"candidate genomes to fetch: {sum(len(e['ranked']) for e in chosen)}")
    for reason, count in reasons.most_common():
        print(f"  excluded, {reason}: {count}")
    for family, count in sorted(families.items()):
        print(f"  {family}: {count} species")


def fetch_batch(accessions, retries=5):
    data = urllib.parse.urlencode({"db": "nuccore", "id": ",".join(accessions),
                                   "rettype": "fasta", "retmode": "text"}).encode()
    for attempt in range(retries):
        try:
            req = urllib.request.Request(EFETCH, data=data, headers={"User-Agent": "python-urllib"})
            with urllib.request.urlopen(req, timeout=300) as resp:
                return resp.read().decode()
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(5 * (attempt + 1))
    return ""


def stage_fetch(args):
    os.makedirs(args.genomes_dir, exist_ok=True)
    with open(args.ranked_csv) as handle:
        wanted = [row["accession"] for row in csv.DictReader(handle)]
    missing = [a for a in wanted if not os.path.exists(os.path.join(args.genomes_dir, a + ".fasta"))]
    print(f"{len(wanted)} candidates, {len(missing)} to download", flush=True)
    for i in range(0, len(missing), args.batch):
        chunk = missing[i:i + args.batch]
        text = fetch_batch(chunk)
        got = 0
        for record in text.split(">")[1:]:
            header, _, body = record.partition("\n")
            accession = header.split()[0]
            if accession in chunk:
                with open(os.path.join(args.genomes_dir, accession + ".fasta"), "w") as out:
                    out.write(">" + header + "\n" + body.strip() + "\n")
                got += 1
        print(f"  {i + len(chunk)}/{len(missing)} requested, {got}/{len(chunk)} received", flush=True)
        time.sleep(0.5)


def read_fasta(path):
    with open(path) as handle:
        lines = handle.read().splitlines()
    return "".join(lines[1:]).upper()


def stage_finalize(args):
    with open(args.ranked_csv) as handle:
        ranked = list(csv.DictReader(handle))
    by_species = collections.defaultdict(list)
    for row in ranked:
        by_species[row["species_tax_id"]].append(row)

    seen_digests = {}
    kept_species, dropped = [], collections.Counter()
    for sid, rows in by_species.items():
        rows.sort(key=lambda r: int(r["rank"]))
        good = []
        for row in rows:
            path = os.path.join(args.genomes_dir, row["accession"] + ".fasta")
            if not os.path.exists(path):
                dropped["not downloaded"] += 1
                continue
            seq = read_fasta(path)
            acgt = sum(seq.count(base) for base in "ACGT")
            if not seq or acgt / len(seq) < args.min_acgt:
                dropped["too many ambiguous bases"] += 1
                continue
            digest = hashlib.sha1(seq.encode()).hexdigest()
            if digest in seen_digests:
                dropped["duplicate sequence"] += 1
                continue
            seen_digests[digest] = row["accession"]
            gc = (seq.count("G") + seq.count("C")) / acgt
            good.append({**row, "length": len(seq), "gc": f"{gc:.4f}", "sha1": digest, "path": path})
            if len(good) == args.max_isolates:
                break
        if len(good) >= args.min_isolates:
            kept_species.append(good)
        else:
            dropped["species below the isolate minimum after quality control"] += 1

    # A family must still hold two species after quality control.
    per_family = collections.Counter(rows[0]["family"] for rows in kept_species)
    kept_species = [rows for rows in kept_species if per_family[rows[0]["family"]] >= 2]

    kept_species.sort(key=lambda rows: (rows[0]["order"], rows[0]["family"], rows[0]["genus"], rows[0]["species"]))
    index = {level: {} for level in ("order", "family", "genus", "species")}
    with open(args.manifest, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["order", "order_idx", "family", "family_idx", "genus", "genus_idx",
                         "species", "species_idx", "species_tax_id", "moltype", "isolate_idx",
                         "fold", "accession", "length", "gc", "isolate", "collection_date",
                         "country", "host", "source", "sha1", "fasta_path"])
        total = 0
        for rows in kept_species:
            first = rows[0]
            for level in index:
                index[level].setdefault(first[level], len(index[level]))
            order = list(range(len(rows)))
            random.Random(int(first["species_tax_id"])).shuffle(order)
            for isolate_idx, position in enumerate(order):
                row = rows[position]
                writer.writerow([row["order"], index["order"][row["order"]],
                                 row["family"], index["family"][row["family"]],
                                 row["genus"], index["genus"][row["genus"]],
                                 row["species"], index["species"][row["species"]],
                                 row["species_tax_id"], row["moltype"], isolate_idx,
                                 isolate_idx % args.k_folds, row["accession"], row["length"],
                                 row["gc"], row["isolate"], row["collection_date"], row["country"],
                                 row["host"], row["source"], row["sha1"], row["path"]])
                total += 1
    print(f"genomes: {total}; species: {len(index['species'])}; genera: {len(index['genus'])}; "
          f"families: {len(index['family'])}; orders: {len(index['order'])}")
    for reason, count in dropped.most_common():
        print(f"  dropped, {reason}: {count}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stage", choices=["select", "fetch", "finalize"])
    parser.add_argument("--survey_dir", default="data/survey")
    parser.add_argument("--ranked_csv", default="data/manifests/candidates_ranked.csv")
    parser.add_argument("--genomes_dir", default="data/genomes")
    parser.add_argument("--manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--min_isolates", type=int, default=5)
    parser.add_argument("--max_isolates", type=int, default=10)
    parser.add_argument("--spares", type=int, default=4)
    parser.add_argument("--species_per_family", type=int, default=12)
    parser.add_argument("--k_folds", type=int, default=5)
    parser.add_argument("--min_acgt", type=float, default=0.999,
                        help="smallest fraction of unambiguous bases; the read simulator skips "
                             "reads over ambiguous bases, so looser values give short specimens")
    parser.add_argument("--min_length", type=int, default=1500,
                        help="shortest reference genome accepted, in bases")
    parser.add_argument("--batch", type=int, default=50)
    args = parser.parse_args()
    {"select": stage_select, "fetch": stage_fetch, "finalize": stage_finalize}[args.stage](args)


if __name__ == "__main__":
    sys.exit(main())
