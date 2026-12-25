#!/usr/bin/env python3
"""
Encode every read of the specimen manifest as a 5-mer occurrence vector.

A read becomes 1024 bits, one per possible 5-mer, set when that 5-mer occurs
anywhere in the read. With k = 5 the vocabulary is the complete set of 4^5
5-mers, so no vocabulary is learned and every input feature is a named
5-mer, which is what the attribution analysis attributes to. A 5-mer that
contains an ambiguous base sets no bit.

Both mates of a pair are kept and treated as independent reads.

Output, under --out_dir:
  kmers.npy      uint8, [reads, 128]: the 1024 bits of each read, packed
  specimen.npy   int32, [reads]: row of the specimen manifest the read is from
  index.csv      the specimen manifest with first_read and n_reads appended

The packed array of the full dataset is a few gigabytes and is loaded whole
onto the GPU for training, which removes the data loader from the loop.
"""

import argparse
import csv
import multiprocessing as mp
import os
import sys

import numpy as np

K = 5
VOCAB = 4 ** K
# A, C, G, T -> 0..3; everything else -> 4.
LOOKUP = np.full(256, 4, dtype=np.uint8)
for _code, _base in enumerate("ACGT"):
    LOOKUP[ord(_base)] = _code
    LOOKUP[ord(_base.lower())] = _code


def kmer_name(index):
    """The 5-mer of a feature index: index 0 is AAAAA, 1023 is TTTTT."""
    return "".join("ACGT"[(index >> (2 * (K - 1 - i))) & 3] for i in range(K))


def encode_sequences(sequences):
    """Occurrence bits of a list of reads, packed to [n, 128] uint8."""
    n = len(sequences)
    packed = np.zeros((n, VOCAB // 8), dtype=np.uint8)
    by_length = {}
    for position, seq in enumerate(sequences):
        by_length.setdefault(len(seq), []).append(position)
    for length, positions in by_length.items():
        if length < K:
            continue
        codes = LOOKUP[np.frombuffer("".join(sequences[p] for p in positions).encode("ascii"),
                                     dtype=np.uint8).reshape(len(positions), length)]
        index = np.zeros((len(positions), length - K + 1), dtype=np.int32)
        invalid = np.zeros_like(index, dtype=bool)
        for offset in range(K):
            window = codes[:, offset:length - K + 1 + offset]
            index = index * 4 + np.minimum(window, 3)
            invalid |= window == 4
        index[invalid] = VOCAB  # a spare column that is dropped below
        bits = np.zeros((len(positions), VOCAB + 1), dtype=bool)
        bits[np.arange(len(positions))[:, None], index] = True
        packed[positions] = np.packbits(bits[:, :VOCAB], axis=1)
    return packed


def read_fastq(path):
    sequences = []
    with open(path) as handle:
        for line_number, line in enumerate(handle):
            if line_number % 4 == 1:
                sequences.append(line.strip())
    return sequences


def encode_specimen(row):
    sequences = read_fastq(row["r1_path"]) + read_fastq(row["r2_path"])
    return encode_sequences(sequences)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--specimen_manifest", default="data/manifests/specimen_manifest.csv")
    parser.add_argument("--out_dir", default="data/encoded")
    parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.specimen_manifest) as handle:
        specimens = list(csv.DictReader(handle))

    with mp.Pool(args.workers) as pool:
        blocks = pool.map(encode_specimen, specimens, chunksize=8)

    first = 0
    for row, block in zip(specimens, blocks):
        row["first_read"], row["n_reads"] = first, len(block)
        first += len(block)
    np.save(os.path.join(args.out_dir, "kmers.npy"), np.concatenate(blocks))
    np.save(os.path.join(args.out_dir, "specimen.npy"),
            np.repeat(np.arange(len(blocks), dtype=np.int32), [len(b) for b in blocks]))
    with open(os.path.join(args.out_dir, "index.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(specimens[0].keys()))
        writer.writeheader()
        writer.writerows(specimens)
    print(f"encoded {first} reads from {len(specimens)} specimens into {args.out_dir}")


if __name__ == "__main__":
    sys.exit(main())
