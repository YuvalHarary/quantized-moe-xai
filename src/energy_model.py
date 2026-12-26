#!/usr/bin/env python3
"""
Speed and energy of one read on the HAMSA-DI core of the Sansa 16 nm chip,
derived from operation counts.

This is a calculation, not a measurement, and nothing is simulated. The
operations of a read are counted exactly (src/integer_reference.py does so
read by read for the integer-only network, and the counts used here are
checked against it); each kind of operation is given a cost in clock cycles
for vector execution on the core; and cycles become time and energy through
the figures published for the fabricated core.

Published figures used (Kra et al., IEEE TCAS-I 71(1), 2024):
  * 48.32 microwatt per MHz under CoreMark, measured in silicon at 16 nm for
    the core with its tightly coupled memories (Table II): 48.32 pJ per cycle
  * 1 GHz at the nominal 0.8 V supply
  * the Xpulp extensions: post-incrementing loads, hardware loops, bit
    counting, and packed byte arithmetic including a four-byte dot product
  * dual issue: a load and an arithmetic instruction complete in one cycle
    when the loop is arranged for it (Figs. 1 and 6)

Cycle costs assumed (instructions at two per cycle). Weights are kept at their
bit width in memory and unpacked to byte lanes as they are used. Below 8 bit the
unpacking adds cycles to the byte multiply-accumulate; in the first layer, where
the weights are only added, a word holds more weights at fewer bits, so fewer
loads are needed per weight and the cost per weight falls slightly.

  first-layer weight addition   8 bit: 1.0   4 bit: 0.9   2 bit: 0.8 cycle
      The input is +1/-1 and sparse, so the layer adds the weight columns of
      the present 5-mers: per four weights a load, a packed add into the
      accumulators and its store, plus unpacking below 8 bit.
  byte multiply-accumulate      8 bit: 0.4   4 bit: 0.75  2 bit: 0.75 cycle
      Two loads and one four-byte dot product with accumulation per four
      products, plus unpacking below 8 bit.
  32-bit XNOR and bit count     2.5 cycles (two loads, xnor, count, add)
  per neuron                    2.5 cycles to requantize (multiply, add,
                                shift, clip, store); 1.5 at 1 bit (compare)
  per class                     1 cycle for the running maximum
  encoding the read             4 cycles per base, 2 per present 5-mer
"""

import argparse
import csv
import glob
import json
import math
import os
import re

PJ_PER_CYCLE = 48.32           # Table II of Kra et al., 16 nm silicon, core + tightly coupled memories
CLOCK_HZ = 1.0e9               # frequency at the nominal 0.8 V supply
READ_LENGTH = 150
PRESENT_KMERS = 130.3          # mean number of distinct 5-mers in a read (measured on 20,000 test reads)
INPUT_BITS = 1024

COST = {
    "first_add": {8: 1.0, 4: 0.9, 2: 0.8},
    "mac": {8: 0.4, 4: 0.75, 2: 0.75},
    "word": 2.5,
    "neuron": {8: 2.5, 4: 2.5, 2: 2.5, 1: 1.5},
    "class": 1.0,
    # An evaluation inside an explanation ends with the log-probability of one class at each network on the path,
    # a log-softmax over the classes of that network. Assumed: 10 cycles per class, added to the running maximum.
    "logprob": 10.0,
    "encode": 4 * READ_LENGTH + 2 * PRESENT_KMERS,
}


def network_operations(hidden, classes, bits, inputs=INPUT_BITS, sparse=True):
    """Operations of one network on a read: inputs -> hidden... -> classes.
    `sparse` says that the input is the read itself, +1/-1 with few +1, so
    that the first layer adds weight columns; a network fed by a shared first
    layer takes dense activations instead."""
    ops = {"first_add": 0.0, "first_word": 0.0, "mac": 0.0, "word": 0.0, "neuron": 0.0, "class": float(classes)}
    shapes, previous = [], inputs
    for width in list(hidden) + [classes]:
        shapes.append((width, previous))
        previous = width
    for index, (n_out, n_in) in enumerate(shapes):
        if index == 0 and sparse:
            if bits == 1:
                ops["first_word"] += n_out * math.ceil(n_in / 32)
            else:
                ops["first_add"] += n_out * PRESENT_KMERS
        elif bits == 1:
            ops["word"] += n_out * math.ceil(n_in / 32)
        else:
            ops["mac"] += n_out * n_in
        if index < len(shapes) - 1:
            ops["neuron"] += n_out
    return ops


def read_operations(hidden, trunk, bits, level_classes, networks_per_level):
    """Operations to classify one read. level_classes: classes decided by the
    network taken at each level; networks_per_level: networks evaluated at
    each level under the gating regime. With a shared first layer (`trunk`),
    `hidden` holds each network's own layers and the first layer is computed
    once."""
    total = {key: 0.0 for key in ("first_add", "first_word", "mac", "word", "neuron", "class")}
    if trunk:
        if bits == 1:
            total["first_word"] += trunk * math.ceil(INPUT_BITS / 32)
        else:
            total["first_add"] += trunk * PRESENT_KMERS
        total["neuron"] += trunk
    for classes, count in zip(level_classes, networks_per_level):
        ops = (network_operations(hidden, classes, bits, inputs=trunk, sparse=False) if trunk
               else network_operations(hidden, classes, bits))
        for key in total:
            total[key] += count * ops[key]
    return total


def cycles_of(ops, bits):
    cycles = COST["encode"]
    if bits == 1:
        cycles += (ops["first_word"] + ops["word"]) * COST["word"]
    else:
        cycles += ops["first_add"] * COST["first_add"][bits] + ops["mac"] * COST["mac"][bits]
    return cycles + ops["neuron"] * COST["neuron"][bits] + ops["class"] * COST["class"]


# Share of the reads of a specimen that follow the path the specimen has voted for (fold 0, Table S11); models
# not listed use `hit_rate`, which is not measured for them.
HIT_RATES = {"64x32": 0.714, "128x64": 0.79}


def dual_core_rows(rows, level_classes, hit_rate=0.893, sync_cycles=100, hit_rates=HIT_RATES):
    """Ways of using the two cores of the chip, for each model: theoretical
    latency of a read, throughput and energy per read.

    one core       the baseline
    two reads      each core classifies its own read: twice the throughput
    split layers   the neurons of every layer are divided between the cores,
                   which meet after each layer (sync_cycles per meeting)
    speculation    reads of one specimen mostly take the same path, so while
                   one core evaluates the genome-type and family gates the
                   other already evaluates the species network of the family
                   the specimen has voted for so far; a wrong guess (1 -
                   hit_rate of reads) repeats the species network
    runner-up      the second core evaluates the second-best branch of each
                   gate at the same time, so top-2 gating costs no latency
    """
    out = []
    for r in rows:
        bits = min(int(r["bits"]), 8)
        hidden = [int(v) for v in r["hidden"].split("x")] if r["hidden"] else []
        rate = hit_rates.get(r["hidden"], hit_rate)
        trunk = int(r["trunk"])
        own = hidden[1:] if trunk else hidden
        nets = [cycles_of(read_operations(own, 0 if trunk else 0, bits, [c], [1]), bits) - COST["encode"]
                if not trunk else
                cycles_of({k: v for k, v in network_operations(own, c, bits, inputs=trunk, sparse=False).items()}, bits)
                - COST["encode"] for c in level_classes]
        shared = 0.0
        if trunk:
            first = {"first_add": trunk * PRESENT_KMERS if bits != 1 else 0.0,
                     "first_word": trunk * math.ceil(INPUT_BITS / 32) if bits == 1 else 0.0,
                     "mac": 0.0, "word": 0.0, "neuron": float(trunk), "class": 0.0}
            shared = cycles_of(first, bits) - COST["encode"]
        encode = COST["encode"]
        single = encode + shared + sum(nets)
        layers = len(own) + 1 + (1 if trunk else 0)
        modes = {
            "one core": (single, CLOCK_HZ / single, single),
            "two reads at a time": (single, 2 * CLOCK_HZ / single, single),
            "split layers": (encode + (shared + sum(nets)) / 2 + sync_cycles * layers * 3,
                             CLOCK_HZ / (encode + (shared + sum(nets)) / 2 + sync_cycles * layers * 3),
                             single + 2 * sync_cycles * layers * 3),
            "speculation": (encode + shared + nets[0] + nets[1] + (1 - rate) * nets[2],
                            CLOCK_HZ / (encode + shared + nets[0] + nets[1] + (1 - rate) * nets[2]),
                            single + (1 - rate) * nets[2]),
            "runner-up in parallel": (single, CLOCK_HZ / single, single + nets[1] + nets[2]),
        }
        for mode, (latency, throughput, work) in modes.items():
            out.append({"model": r["model"], "bits": r["bits"], "storage_kb": r["storage_kb"], "mode": mode,
                        "latency_microseconds": latency / CLOCK_HZ * 1e6, "reads_per_second": throughput,
                        "microjoule_per_read": work * PJ_PER_CYCLE * 1e-6})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", default="results/runs")
    parser.add_argument("--integer", default="results/integer")
    parser.add_argument("--out", default="results/energy_model.csv")
    args = parser.parse_args()

    # Classes decided by the network a read meets at each level, averaged over
    # reads of the main dataset: 5 genome types, then that type's families,
    # then that family's species.
    level_classes = [5, 5.6, 10.6]
    regimes = {"hard": [1, 1, 1], "top-2": [1, 2, 2], "soft": [1, 5, 24]}
    rows, checks = [], []
    for path in sorted(glob.glob(os.path.join(args.runs, "gtype-family-species_b*_f0_s0*.json"))):
        if re.search(r"_(pilot|long|pernode|bs1024|xlong|smoke)\.json$", path):
            continue
        with open(path) as handle:
            r = json.load(handle)
        trunk, hidden, bits = r.get("trunk", 0), r["hidden"], r["bits"]
        own = hidden[1:] if trunk else hidden           # each network's own layers after a shared first layer
        engine_bits = min(bits, 8)                      # a 32-bit network is costed as 8-bit integer code: a reference only
        row = {"model": ("shared %d" % trunk + (" + %s" % "x".join(map(str, own)) if own else "")
                         if trunk else ("x".join(map(str, hidden)) if hidden else "linear")),
               "trunk": trunk, "hidden": "x".join(map(str, hidden)), "bits": bits,
               "weights_millions": r["weight_bits"] / bits / 1e6, "storage_kb": r["weight_bits"] / 8e3,
               "read_accuracy": r["per_read"]["hard_leaf"], "specimen_accuracy": r["per_specimen"]["hard_leaf"]}
        for regime, counts in regimes.items():
            ops = read_operations(own if trunk else hidden, trunk, engine_bits, level_classes, counts)
            cycles = cycles_of(ops, engine_bits)
            row[f"cycles_{regime}"] = round(cycles)
            row[f"microjoule_{regime}"] = cycles * PJ_PER_CYCLE * 1e-6
            if regime == "hard":
                counted = ops
                # weight bytes one read reads: packed codes of the first-layer columns of the present 5-mers
                # (2 to 8 bits) or of all inputs (1 bit: 32-bit words) and of the later layers
                row["weight_kb_read_hard"] = ((ops["first_add"] + ops["mac"]) * engine_bits / 8
                                              + (ops["first_word"] + ops["word"]) * 4) / 1e3
        row["reads_per_second_hard"] = CLOCK_HZ / row["cycles_hard"]
        row["milliwatt"] = PJ_PER_CYCLE * 1e-12 * CLOCK_HZ * 1e3
        rows.append(row)
        # Check the counts against the exact per-read counts of the integer reference.
        name = os.path.basename(path).replace("gtype-family-species_", "")
        exact_path = os.path.join(args.integer, name)
        if os.path.exists(exact_path):
            with open(exact_path) as handle:
                exact = json.load(handle)["operations_per_read"]
            for key in ("first_add", "first_word", "mac", "word", "neuron"):
                if exact[key]["mean"] > 0:
                    checks.append(abs(counted[key] - exact[key]["mean"]) / exact[key]["mean"])
    rows.sort(key=lambda x: (x["trunk"] > 0, -x["weights_millions"], -x["bits"]))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{'model':<16}{'bits':>5}{'KB':>9}{'cycles':>9}{'uJ/read':>9}{'reads/s':>9}{'read%':>7}{'spec%':>7}")
    for x in rows:
        print(f"{x['model']:<16}{x['bits']:>5}{x['storage_kb']:>9.0f}{x['cycles_hard']:>9}"
              f"{x['microjoule_hard']:>9.2f}{x['reads_per_second_hard']:>9.0f}{100 * x['read_accuracy']:>7.1f}"
              f"{100 * x['specimen_accuracy']:>7.1f}")
    dual = dual_core_rows([r for r in rows if r["bits"] in (4, 2, 1)], level_classes)
    with open(os.path.join(os.path.dirname(args.out), "dual_core.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dual[0].keys()))
        writer.writeheader()
        writer.writerows(dual)
    if checks:
        print(f"operation counts against the integer reference: {len(checks)} comparisons, "
              f"largest difference {100 * max(checks):.1f}%")


if __name__ == "__main__":
    main()
