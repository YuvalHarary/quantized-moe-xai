#!/usr/bin/env python3
"""
Reads that are not viral: human and bacterial background for the reject class.

A sequenced sample is mostly host and bacteria. To let the tree say "none of
my species", its root is given a sixth class trained on such reads
(src/reject_root.py). This script builds them, with the same simulator, error
profile and read length as the viral specimens.

Training and test background come from different sources, so that rejection
is tested on sequence the root has not seen: different human chromosomes, and
bacteria of different genera.

  fetch   download the genomes                    -> data/background/genomes/
  reads   simulate and encode                     -> data/background/{train,test}_kmers.npy
                                                     data/background/{train,test}_source.npy
                                                     data/background/sources.csv

Human chromosomes are from the UCSC copy of GRCh38; bacterial reference
genomes from NCBI by accession.
"""

import argparse
import csv
import gzip
import os
import shutil
import subprocess
import sys
import time
import urllib.request

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from encode_reads import encode_sequences, read_fastq  # noqa: E402

UCSC = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/{}.fa.gz"
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id={}&rettype=fasta&retmode=text"

# (name, kind, split, source id, read pairs)
SOURCES = [
    ("human chr1", "human", "train", "chr1", 100000),
    ("human chr8", "human", "train", "chr8", 100000),
    ("human chr15", "human", "train", "chr15", 100000),
    ("human chr19", "human", "test", "chr19", 50000),
    ("human chr21", "human", "test", "chr21", 50000),
    ("Escherichia coli K-12", "bacteria", "train", "NC_000913.3", 40000),
    ("Staphylococcus aureus NCTC 8325", "bacteria", "train", "NC_007795.1", 40000),
    ("Pseudomonas aeruginosa PAO1", "bacteria", "train", "NC_002516.2", 40000),
    ("Bacillus subtilis 168", "bacteria", "train", "NC_000964.3", 40000),
    ("Mycobacterium tuberculosis H37Rv", "bacteria", "train", "NC_000962.3", 40000),
    ("Bacteroides thetaiotaomicron VPI-5482", "bacteria", "train", "NC_004663.1", 40000),
    ("Streptococcus pneumoniae TIGR4", "bacteria", "train", "NC_003028.3", 40000),
    ("Campylobacter jejuni NCTC 11168", "bacteria", "train", "NC_002163.1", 40000),
    ("Klebsiella pneumoniae HS11286", "bacteria", "test", "NC_016845.1", 25000),
    ("Listeria monocytogenes EGD-e", "bacteria", "test", "NC_003210.1", 25000),
    ("Acinetobacter baumannii ACICU", "bacteria", "test", "NC_010611.1", 25000),
    ("Clostridioides difficile 630", "bacteria", "test", "NC_009089.1", 25000),
]


def path_of(root, source_id):
    return os.path.join(root, "genomes", source_id + ".fa")


def stage_fetch(args):
    os.makedirs(os.path.join(args.root, "genomes"), exist_ok=True)
    for name, kind, split, source_id, _ in SOURCES:
        target = path_of(args.root, source_id)
        if os.path.exists(target):
            continue
        url = (UCSC if kind == "human" else EFETCH).format(source_id)
        for attempt in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-urllib"}),
                                            timeout=600) as resp, open(target + ".part", "wb") as out:
                    shutil.copyfileobj(gzip.GzipFile(fileobj=resp) if kind == "human" else resp, out)
                os.replace(target + ".part", target)
                break
            except Exception as error:                      # noqa: BLE001
                print(f"{name}: attempt {attempt + 1} failed ({error})", flush=True)
                time.sleep(5 * (attempt + 1))
        with open(target) as handle:
            header = handle.readline().strip()
        print(f"{name}: {os.path.getsize(target) / 1e6:.1f} MB, {header[:70]}", flush=True)
        time.sleep(0.5)


def stage_reads(args):
    rows = []
    blocks = {"train": [], "test": []}
    labels = {"train": [], "test": []}
    for number, (name, kind, split, source_id, pairs) in enumerate(SOURCES):
        prefix = os.path.join(args.root, "reads", source_id + "_")
        os.makedirs(os.path.dirname(prefix), exist_ok=True)
        if not os.path.exists(prefix + "1.fq"):
            done = subprocess.run(["art_illumina", "-ss", "HS25", "-i", path_of(args.root, source_id), "-p",
                                   "-l", "150", "-c", str(pairs), "-m", "300", "-s", "10",
                                   "-rs", str(1000 + number), "-o", prefix, "-na", "-q"],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            if done.returncode != 0:
                sys.exit(f"ART failed for {name}: {done.stderr[-300:]}")
        # Reads that fall in unsequenced stretches of the reference are dropped.
        reads = [s for s in read_fastq(prefix + "1.fq") + read_fastq(prefix + "2.fq") if s.count("N") <= 1]
        blocks[split].append(encode_sequences(reads))
        labels[split].append(np.full(len(reads), number, dtype=np.int16))
        rows.append({"index": number, "name": name, "kind": kind, "split": split, "source": source_id,
                     "reads": len(reads)})
        print(f"{name}: {len(reads)} reads", flush=True)
    for split in blocks:
        np.save(os.path.join(args.root, f"{split}_kmers.npy"), np.concatenate(blocks[split]))
        np.save(os.path.join(args.root, f"{split}_source.npy"), np.concatenate(labels[split]))
    with open(os.path.join(args.root, "sources.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stage", choices=["fetch", "reads"])
    parser.add_argument("--root", default="data/background")
    args = parser.parse_args()
    {"fetch": stage_fetch, "reads": stage_reads}[args.stage](args)


if __name__ == "__main__":
    sys.exit(main())
