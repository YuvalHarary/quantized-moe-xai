#!/usr/bin/env python3
"""
Kraken2 and the trees on one core of the same server: time per read.

The energy figures of the trees elsewhere are calculated for the target chip.
This puts both methods on one machine instead: the same reads, one thread
each, on the processor of the training server.

  Kraken2   classification time as Kraken2 reports it (database loading is
            not included), --threads 1
  tree      a plain floating-point implementation in PyTorch restricted to
            one thread, hard gating: the read is encoded to its 5-mer
            presence vector and passes three networks. Encoding and the
            networks are timed separately. The quantization of the weights is
            not exploited here, so every bit width costs the same.

The server's energy counters cannot be read without administrator rights, so
energy is time on one core multiplied by a nominal power per core
(--watts_per_core, default the processor's rated power divided by its cores).
It is an estimate that scales both methods alike; the ratio of the two is the
ratio of the measured times.

    python src/same_machine.py --checkpoints checkpoints/a.pt --kraken_db data/kraken2/db_fold0 --out results/same_machine.json
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import csv
import json
import re
import subprocess
import time

import torch

from encode_reads import encode_sequences, read_fastq
from explain import load_tree
from reject_root import classify, unpack_bits
from tree import Dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--kraken_db", required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--specimen_manifest", default="data/manifests/specimen_manifest.csv")
    parser.add_argument("--encoded_dir", default="data/encoded")
    parser.add_argument("--genome_manifest", default="data/manifests/genome_manifest.csv")
    parser.add_argument("--reads", type=int, default=200000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--watts_per_core", type=float, default=270 / 32,
                        help="nominal power of one core: Xeon Gold 6530, 270 W rated, 32 cores")
    parser.add_argument("--work", default="data/kraken2")
    parser.add_argument("--out", default="results/same_machine.json")
    args = parser.parse_args()
    torch.set_num_threads(1)

    # ---- the same reads for both: an equal number from every test specimen ----
    with open(args.specimen_manifest) as handle:
        specimens = [s for s in csv.DictReader(handle) if int(s["fold"]) == args.fold]
    per_specimen = max(1, args.reads // len(specimens))
    sample = os.path.join(args.work, f"bench_fold{args.fold}.fq")
    count = 0
    with open(sample, "w") as out:
        for s in specimens:
            with open(s["r1_path"]) as fastq:
                for line_number, line in enumerate(fastq):
                    if line_number >= 4 * per_specimen:
                        break
                    out.write(line)
                    count += line_number % 4 == 0
    sequences = read_fastq(sample)
    assert len(sequences) == count
    result = {"reads": count, "threads": 1, "watts_per_core": args.watts_per_core,
              "processor": next((line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name")), "")}

    # ---- Kraken2 ----
    times = []
    for _ in range(args.repeats + 1):                                   # the first run fills the file cache
        done = subprocess.run(["kraken2", "--db", args.kraken_db, "--threads", "1", "--output", "-", sample],
                              check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        match = re.search(r"processed in ([0-9.]+)s", done.stderr)
        times.append(float(match.group(1)))
    seconds = min(times[1:])
    result["kraken2"] = {"seconds": seconds, "microseconds_per_read": 1e6 * seconds / count,
                         "reads_per_second": count / seconds, "all_runs_seconds": times[1:],
                         "microjoule_per_read": 1e6 * seconds / count * args.watts_per_core}
    print("Kraken2", json.dumps(result["kraken2"]), flush=True)

    # ---- the trees ----
    device = torch.device("cpu")
    data, result["trees"] = None, []
    encode_times = []
    for _ in range(args.repeats):
        t0 = time.perf_counter()
        packed = encode_sequences(sequences)
        encode_times.append(time.perf_counter() - t0)
    encode_seconds = min(encode_times)
    packed = torch.from_numpy(packed)
    for path in args.checkpoints:
        train_args = torch.load(path, map_location="cpu", weights_only=False)["args"]
        if data is None:
            data = Dataset(args.encoded_dir, args.genome_manifest, train_args["levels"], device)
        models, _ = load_tree(path, data, device)
        times = []
        with torch.no_grad():
            for _ in range(args.repeats):
                t0 = time.perf_counter()
                for start in range(0, count, args.batch):
                    classify(models, data, unpack_bits(packed[start:start + args.batch]))
                times.append(time.perf_counter() - t0)
        seconds = min(times)
        total = seconds + encode_seconds
        row = {"checkpoint": path, "bits": train_args["bits"], "hidden": train_args["hidden"],
               "network_seconds": seconds, "encode_seconds": encode_seconds,
               "microseconds_per_read": 1e6 * total / count, "microseconds_per_read_networks": 1e6 * seconds / count,
               "reads_per_second": count / total, "microjoule_per_read": 1e6 * total / count * args.watts_per_core,
               "microjoule_per_read_networks": 1e6 * seconds / count * args.watts_per_core}
        result["trees"].append(row)
        print(json.dumps(row), flush=True)

    os.remove(sample)
    with open(args.out, "w") as handle:
        json.dump(result, handle, indent=1)


if __name__ == "__main__":
    main()
