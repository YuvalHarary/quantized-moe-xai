#!/usr/bin/env python3
"""
Real sequenced reads for an external test: public Illumina runs of species the
classifier knows.

For each chosen species the script searches the NCBI Sequence Read Archive for
paired-end Illumina runs filed under that species (or any strain beneath it),
keeps a few from different projects, and downloads the first reads of each.
Unlike the simulated specimens, a real run also holds reads of the host and of
anything else in the sample, so only the specimen has a label, not each read.

  select   choose species and runs               -> data/manifests/sra_runs.csv
  fetch    download the first --spots read pairs -> data/sra/<run>_{1,2}.fastq

Species are taken from the genome manifest: those whose genomes are mostly from
human hosts, since those are the ones clinical runs exist for. Uses the NCBI
E-utilities (no account, no e-mail) and fastq-dump from the SRA toolkit.
"""

import argparse
import collections
import csv
import io
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"


def get(endpoint, **params):
    url = EUTILS + endpoint + "?" + urllib.parse.urlencode(params)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-urllib"}),
                                        timeout=120) as resp:
                time.sleep(0.4)
                return resp.read().decode()
        except Exception:
            time.sleep(3 * (attempt + 1))
    return ""


def stage_select(args):
    with open(args.genome_manifest) as handle:
        genomes = list(csv.DictReader(handle))
    by_species = collections.defaultdict(list)
    for g in genomes:
        by_species[(g["family"], g["species"], g["species_tax_id"])].append(g)
    human = [(key, rows) for key, rows in by_species.items()
             if sum(r["host"] == "Homo sapiens" for r in rows) >= 0.7 * len(rows)]
    # At most three species per family, so that the test spans the taxonomy.
    per_family = collections.Counter()
    chosen = []
    for key, rows in sorted(human, key=lambda item: (item[0][0], item[0][1])):
        if per_family[key[0]] < 3:
            per_family[key[0]] += 1
            chosen.append(key)
    out_rows = []
    for family, species, taxid in chosen:
        term = (f'txid{taxid}[Organism:exp] AND "platform illumina"[Properties] '
                f'AND "library layout paired"[Properties] AND "filetype fastq"[Properties]')
        found = get("esearch.fcgi", db="sra", term=term, retmax=120)
        ids = [part.split("</Id>")[0] for part in found.split("<Id>")[1:]]
        if not ids:
            print(f"{species}: no runs", flush=True)
            continue
        info = get("efetch.fcgi", db="sra", id=",".join(ids), rettype="runinfo", retmode="text")
        runs = [r for r in csv.DictReader(io.StringIO(info)) if r.get("Run")]
        good, projects = [], set()
        for r in runs:
            try:
                spots, length, size = int(r["spots"]), int(r["avgLength"]), float(r["size_MB"])
            except (ValueError, KeyError):
                continue
            # Paired runs of at least 2 x 150 bases, not tiny and not enormous.
            if (r["LibraryLayout"] == "PAIRED" and r["Platform"] == "ILLUMINA" and length >= 300
                    and spots >= args.spots and 5 <= size <= 3000 and r["BioProject"] not in projects):
                projects.add(r["BioProject"])
                good.append(r)
            if len(good) == args.runs_per_species:
                break
        print(f"{species}: {len(runs)} runs listed, {len(good)} kept", flush=True)
        for r in good:
            out_rows.append({"family": family, "species": species, "species_tax_id": taxid, "run": r["Run"],
                             "bioproject": r["BioProject"], "strategy": r["LibraryStrategy"],
                             "source": r["LibrarySource"], "model": r["Model"], "spots": r["spots"],
                             "avg_length": r["avgLength"], "size_mb": r["size_MB"],
                             "organism": r["ScientificName"]})
    os.makedirs(os.path.dirname(args.runs_csv), exist_ok=True)
    with open(args.runs_csv, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"selected {len(out_rows)} runs of {len({r['species'] for r in out_rows})} species")


def stage_fetch(args):
    os.makedirs(args.sra_dir, exist_ok=True)
    with open(args.runs_csv) as handle:
        runs = list(csv.DictReader(handle))
    for r in runs:
        target = os.path.join(args.sra_dir, r["run"] + "_1.fastq")
        if os.path.exists(target):
            continue
        done = subprocess.run(["fastq-dump", "-X", str(args.spots), "--split-files", "--skip-technical",
                               "-O", args.sra_dir, r["run"]], capture_output=True, text=True)
        ok = done.returncode == 0 and os.path.exists(target)
        print(f"{r['run']} ({r['species']}): {'ok' if ok else 'FAILED ' + done.stderr[-200:]}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stage", choices=["select", "fetch"])
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--runs_csv", default="data/manifests/sra_runs.csv")
    parser.add_argument("--sra_dir", default="data/sra")
    parser.add_argument("--runs_per_species", type=int, default=2)
    parser.add_argument("--spots", type=int, default=20000, help="read pairs taken from each run")
    args = parser.parse_args()
    {"select": stage_select, "fetch": stage_fetch}[args.stage](args)


if __name__ == "__main__":
    sys.exit(main())
