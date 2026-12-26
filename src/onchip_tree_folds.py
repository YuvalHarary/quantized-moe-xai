#!/usr/bin/env python3
"""
The tree within the 96 kB data memory of the chip, fold by fold (a recount of Table 6 and of Table S8, row 96).

The figures of the paper for this tree are means over five folds, and the best tree within the budget is not the same
on every fold. This script writes one row per fold for the tree that src/compose_budgets.py selects (the best
validation accuracy per specimen within the budget), the row of their means, and, for comparison, the composition
selected on fold 0 evaluated on every fold:

  composition     hidden units and precision of the root, the family networks and the species networks
  storage         of the weights, by level (from the tree definition; checked against results/compose/f*.csv) and of
                  the per-neuron constants of the integer-only form (src/integer_reference.py: two 32-bit words per
                  hidden neuron at 2 to 8 bits, 17 bits at 1 bit)
  cycles, energy  per read, as in src/compose_tree.py and src/energy_model.py; reads per second at 300 and 850 MHz
  explanation     cycles of one incremental evaluation, energy of an explanation with 128 permutations and the
                  number of classifications it equals, as in src/onchip_explain_cost.py
  accuracy        per specimen on the test fold, voted over every fourth read (1,000 reads, results/compose) and,
                  for the selected trees, over all 4,000 reads (results/forwarding/specimens_all_reads.csv)

The mean row follows src/onchip_explain_cost.py: cycles are averaged over the folds and the rates and the number of
classifications are computed from the mean cycles.

A second file gives the data memory that the classification routine needs beside the weights, for every distinct
composition. Assumptions, none of them measured:

  packed input          1,024 bits, one per 5-mer
  accumulators          32 bits for each neuron of the widest layer (src/integer_reference.py checks that the sum
                        times the multiplier, and the offset, fit 32 bits); with 16 bits, which hold every sum of a
                        network of at most 4 bits, half of it
  activations           one byte for each neuron of the widest layer (the codes are unpacked to byte lanes for the
                        four-byte dot product); the second hidden layer reuses the buffers of the first
  output scores         32 bits for each class of the largest network on a path (12 species); for a linear network
                        they are its accumulators
  class constants       not in the storage of the paper: a linear network with the sparse first layer returns, for
                        each class, twice the sum over the present 5-mers minus the sum of all weights of the class,
                        so it holds one constant per class (16 bits each suffice up to 4 bits). With hidden layers
                        this constant is folded into the offset of the neuron.

Needs only the CSV files and src/energy_model.py; no GPU.

    python src/onchip_tree_folds.py --out results/onchip_tree_folds.csv --memory_out results/onchip_tree_memory.csv
"""

import argparse
import ast
import csv
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from compose_budgets import DEFAULT_DIR, best                         # noqa: E402
from energy_model import COST, INPUT_BITS, PJ_PER_CYCLE, PRESENT_KMERS  # noqa: E402
from explain_cost import LEVEL_CLASSES                                # noqa: E402
from onchip_explain_cost import network_cycles, parse                 # noqa: E402

ROOT = os.path.join(HERE, "..")
CLOCKS_MHZ = (300, 850)        # the two clocks at which the paper states speed; the energy per cycle is that at 300 MHz
PERMUTATIONS = 128
LEVELS = ("root", "family", "species")


INDEX = os.path.join(ROOT, "data", "encoded", "index.csv")
MANIFEST = os.path.join(ROOT, "data", "manifests", "genome_manifest.csv")


SPECIES = os.path.join(ROOT, "results", "tree_species.csv")


def specimens(index=INDEX, manifest=MANIFEST, stored=SPECIES):
    """(genome type, family, species, reads) of every specimen, with the genome types of src/tree.py; the reads
    themselves are not loaded. The totals per species are kept in results/tree_species.csv, and they are returned
    instead, one entry per species, when the reads have not been generated."""
    if not os.path.exists(index):
        with open(stored, newline="") as handle:
            return [(row["genome_type"], row["family"], row["species"], int(row["reads"])) for row in csv.DictReader(handle)]
    found = count_specimens(index, manifest)
    if index == INDEX and manifest == MANIFEST:
        totals = {}
        for gtype, family, species, n_reads in found:
            totals[(gtype, family, species)] = totals.get((gtype, family, species), 0) + n_reads
        with open(stored, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["genome_type", "family", "species", "reads"])
            writer.writerows([*key, reads] for key, reads in sorted(totals.items()))
    return found


def count_specimens(index=INDEX, manifest=MANIFEST):
    with open(os.path.join(HERE, "tree.py")) as handle:               # the grouping of src/tree.py, read not imported (torch)
        assign = next(n for n in ast.parse(handle.read()).body if isinstance(n, ast.Assign)
                      and getattr(n.targets[0], "id", "") == "GENOME_TYPE")
    genome_type = ast.literal_eval(assign.value)
    with open(manifest, newline="") as handle:
        moltype = {row["accession"]: row["moltype"] for row in csv.DictReader(handle)}
    with open(index, newline="") as handle:
        return [(genome_type[moltype[row["accession"]]], row["family"], row["species"], int(row["n_reads"]))
                for row in csv.DictReader(handle)]


def tree_shape(index=INDEX, manifest=MANIFEST):
    """The tree of src/tree.py: the classes of every network, by level, and the reads beneath it. Returns
    [{node: (classes, reads)}] for the root, the family networks and the species networks."""
    children = [{}, {}, {}]
    reads = [{}, {}, {}]
    for gtype, family, species, n_reads in specimens(index, manifest):
        for depth, (node, child) in enumerate((("root", gtype), (gtype, family), (family, species))):
            children[depth].setdefault(node, set()).add(child)
            reads[depth][node] = reads[depth].get(node, 0) + n_reads
    return [{node: (len(children[d][node]), reads[d][node]) for node in children[d]} for d in range(3)]


def level_weights(tag, shape_of_level):
    """Weights of all networks of one level for a variant such as '64x32@2' (no biases; a node with one child has
    no network)."""
    hidden, _ = parse(tag)
    total = 0
    for classes, _ in shape_of_level.values():
        if classes < 2:
            continue
        previous = INPUT_BITS
        for width in hidden + [classes]:
            total += width * previous
            previous = width
    return total


def describe(tree, shape):
    """Everything the table reports for one combination of results/compose/f*.csv."""
    tags = [tree[level] for level in LEVELS]
    row = {}
    for level, tag in zip(LEVELS, tags):
        hidden, bits = parse(tag)
        row[level] = tag
        row[f"{level}_hidden"] = "x".join(map(str, hidden)) if hidden else "linear"
        row[f"{level}_bits"] = bits
    row["storage_kb"] = float(tree["storage_kb"])
    constants = 0.0
    for depth, (level, tag) in enumerate(zip(LEVELS, tags)):
        hidden, bits = parse(tag)
        row[f"storage_{level}_kb"] = level_weights(tag, shape[depth]) * bits / 8e3
        networks = sum(1 for classes, _ in shape[depth].values() if classes > 1)
        constants += networks * sum(hidden) * (17 if bits == 1 else 64) / 8e3
    assert abs(sum(row[f"storage_{level}_kb"] for level in LEVELS) - row["storage_kb"]) < 1e-3, row
    row["neuron_constants_kb"] = constants
    per_network = [network_cycles(tag, classes) for tag, classes in zip(tags, LEVEL_CLASSES[234])]
    row["cycles_per_read"] = COST["encode"] + sum(full for full, _ in per_network)
    assert abs(row["cycles_per_read"] - float(tree["cycles"])) < 1, (row["cycles_per_read"], tree["cycles"])
    row["cycles_per_explanation_evaluation"] = sum(inc for _, inc in per_network)
    row["specimens_correct_1000_reads"] = 100 * float(tree["test_specimen"])
    row["validation_specimens_correct"] = 100 * float(tree["val_specimen"])
    return row


def derive(row):
    """Energy, speed and the cost of an explanation from the cycles of a row."""
    row["microjoule_per_read"] = row["cycles_per_read"] * PJ_PER_CYCLE * 1e-6
    for mhz in CLOCKS_MHZ:
        row[f"reads_per_second_{mhz}mhz"] = mhz * 1e6 / row["cycles_per_read"]
    cycles = (PERMUTATIONS * PRESENT_KMERS + 2) * row["cycles_per_explanation_evaluation"]
    row[f"millijoule_explanation_{PERMUTATIONS}"] = cycles * PJ_PER_CYCLE * 1e-9
    row[f"classifications_per_explanation_{PERMUTATIONS}"] = cycles / row["cycles_per_read"]
    return row


MEANED = ("storage_kb", "storage_root_kb", "storage_family_kb", "storage_species_kb", "neuron_constants_kb",
          "cycles_per_read", "cycles_per_explanation_evaluation", "specimens_correct_1000_reads",
          "specimens_correct_4000_reads", "validation_specimens_correct")


def mean_row(rows, selection):
    out = {"selection": selection, "fold": "mean"}
    for key in MEANED:
        values = [r[key] for r in rows if r.get(key, "") != ""]
        out[key] = statistics.mean(values) if len(values) == len(rows) else ""
    out["specimens_correct_1000_reads_sd"] = statistics.stdev(r["specimens_correct_1000_reads"] for r in rows)
    return derive(out)


def memory_rows(row, shape):
    """Data memory of the classification routine beside the weights, in bytes, for one composition."""
    widths = [w for level in LEVELS for w in parse(row[level])[0]]
    most_classes = max(classes for level in shape for classes, _ in level.values())
    widest = max(widths) if widths else most_classes
    linear_classes = sum(classes for depth, level in enumerate(LEVELS) if not parse(row[level])[0] and parse(row[level])[1] > 1
                         for classes, _ in shape[depth].values() if classes > 1)
    items = [
        ("weights", row["storage_kb"] * 1e3, "as in results/compose"),
        ("per-neuron constants", row["neuron_constants_kb"] * 1e3, "two 32-bit words per hidden neuron, 17 bits at 1 bit"),
        ("per-class constants of the linear networks", linear_classes * 2, f"{linear_classes} classes, 16 bits each; not counted in the paper"),
        ("packed input", INPUT_BITS / 8, "1,024 bits"),
        ("accumulators of the widest layer", widest * 4, f"{widest} neurons, 32 bits each"),
        ("activations of the widest layer", widest * 1, f"{widest} neurons, one byte each"),
        ("output scores", most_classes * 4, f"{most_classes} classes, 32 bits each"),
    ]
    working = sum(size for name, size, _ in items[3:])
    items.append(("working memory (last four rows)", working, "with 16-bit accumulators and scores: %d" % (working - widest * 2 - most_classes * 2)))
    species = sum(classes for classes, _ in shape[2].values())
    items.append(("vote counters of the specimen", species * 2, f"{species} species, 16 bits each (a specimen has about 4,000 reads)"))
    total = sum(size for name, size, _ in items[:7]) + species * 2
    items.append(("total", total, "of 96,000 bytes; %d free" % (96000 - total)))
    tree = " / ".join(row[level] for level in LEVELS)
    return [{"tree": tree, "item": name, "bytes": round(size), "assumption": note} for name, size, note in items]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default=DEFAULT_DIR, help="folder with f0.csv to f4.csv from compose_tree.py")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--budget", type=float, default=96, help="weights, in kB")
    parser.add_argument("--all_reads", default=os.path.join(ROOT, "results", "forwarding", "specimens_all_reads.csv"),
                        help="per-specimen records of src/forwarding_curve.py with --every 1")
    parser.add_argument("--fixed_all_reads", default=os.path.join(ROOT, "results", "forwarding", "specimens_fixed_all_reads.csv"),
                        help="the same records for the composition of the first fold applied to every fold "
                             "(src/forwarding_curve.py margins --composition ... --every 1)")
    parser.add_argument("--out", default=None, help="write the table as CSV")
    parser.add_argument("--memory_out", default=None, help="write the memory of the routine as CSV")
    args = parser.parse_args()
    folds = [int(f) for f in args.folds.split(",")]
    shape = tree_shape()

    # The classes a read meets at each level: those assumed by the energy model against the tree itself.
    met = [sum(classes * n for classes, n in level.values()) / sum(n for _, n in level.values()) for level in shape]
    print("classes of the network a read meets at each level: energy model " + ", ".join(f"{v:g}" for v in LEVEL_CLASSES[234])
          + "; tree, averaged over all reads " + ", ".join(f"{v:.2f}" for v in met))

    all_reads, fixed_all_reads = {}, {}
    for path, record in ((args.all_reads, all_reads), (args.fixed_all_reads, fixed_all_reads)):
        if os.path.exists(path):
            with open(path, newline="") as handle:
                for r in csv.DictReader(handle):
                    if r["model"] == f"mixed{args.budget:g}kB" and r["split"] == "test":
                        record.setdefault(int(r["fold"]), []).append(int(r["correct"]))

    tables = {}
    for fold in folds:
        with open(os.path.join(args.dir, f"f{fold}.csv"), newline="") as handle:
            tables[fold] = list(csv.DictReader(handle))
    selected, fixed = [], []
    reference = best(tables[folds[0]], args.budget)
    for fold in folds:
        row = {"selection": "best on the validation fold", "fold": fold, **describe(best(tables[fold], args.budget), shape)}
        row["specimens_correct_4000_reads"] = 100 * statistics.mean(all_reads[fold]) if fold in all_reads else ""
        selected.append(derive(row))
        same = [r for r in tables[fold] if all(r[level] == reference[level] for level in LEVELS)]
        row = {"selection": f"composition of fold {folds[0]}", "fold": fold, **describe(same[0], shape)}
        if fold in fixed_all_reads:
            row["specimens_correct_4000_reads"] = 100 * statistics.mean(fixed_all_reads[fold])
        else:  # without that file, the 4,000-read vote is on record only where the fold selects this composition
            row["specimens_correct_4000_reads"] = selected[-1]["specimens_correct_4000_reads"] if all(
                row[level] == selected[-1][level] for level in LEVELS) else ""
        fixed.append(derive(row))
    rows = selected + [mean_row(selected, "best on the validation fold")] + fixed + [mean_row(fixed, f"composition of fold {folds[0]}")]

    header = ["selection", "fold", "root", "family", "species", "root_hidden", "root_bits", "family_hidden", "family_bits",
              "species_hidden", "species_bits", "storage_kb", "storage_root_kb", "storage_family_kb", "storage_species_kb",
              "neuron_constants_kb", "cycles_per_read", "microjoule_per_read", "reads_per_second_300mhz",
              "reads_per_second_850mhz", "cycles_per_explanation_evaluation", f"millijoule_explanation_{PERMUTATIONS}",
              f"classifications_per_explanation_{PERMUTATIONS}", "specimens_correct_1000_reads",
              "specimens_correct_1000_reads_sd", "specimens_correct_4000_reads", "validation_specimens_correct"]
    print(f"{'fold':>5} {'root':>9} {'family':>9} {'species':>9} {'kB':>6} {'cycles':>7} {'uJ':>6} {'r/s 300':>8} {'r/s 850':>8} "
          f"{'eval':>6} {'mJ':>6} {'class.':>7} {'%1000':>6} {'%4000':>6}")
    for r in rows:
        if r["fold"] in (folds[0], "mean") or r is rows[0]:
            print(r["selection"] if r["fold"] != "mean" else "", end="\n" if r["fold"] != "mean" else "")
        acc4 = f"{r['specimens_correct_4000_reads']:6.2f}" if r["specimens_correct_4000_reads"] != "" else "     -"
        print(f"{r['fold']:>5} {r.get('root', ''):>9} {r.get('family', ''):>9} {r.get('species', ''):>9} {r['storage_kb']:6.1f} "
              f"{r['cycles_per_read']:7.0f} {r['microjoule_per_read']:6.3f} {r['reads_per_second_300mhz']:8.0f} "
              f"{r['reads_per_second_850mhz']:8.0f} {r['cycles_per_explanation_evaluation']:6.0f} "
              f"{r[f'millijoule_explanation_{PERMUTATIONS}']:6.3f} {r[f'classifications_per_explanation_{PERMUTATIONS}']:7.0f} "
              f"{r['specimens_correct_1000_reads']:6.2f} {acc4}")

    # The on-chip tree of the paper is the composition of the first fold on every fold (the last row).
    mean = rows[-1]
    paper = {"cycles_per_read": (11200, 100), "microjoule_per_read": (0.54, 0.01),
             "cycles_per_explanation_evaluation": (2190, 10), f"millijoule_explanation_{PERMUTATIONS}": (1.77, 0.01),
             f"classifications_per_explanation_{PERMUTATIONS}": (3300, 100), "specimens_correct_1000_reads": (95.7, 0.1),
             "specimens_correct_4000_reads": (96.1, 0.1), "storage_kb": (89, 1), "reads_per_second_300mhz": (27000, 1000),
             "reads_per_second_850mhz": (76000, 1000)}
    print("the composition of the first fold on every fold against the figures of the paper:")
    for key, (printed, unit) in paper.items():
        agrees = mean[key] != "" and round(mean[key] / unit) == round(printed / unit)
        print(f"  {key:<40} {mean[key]:>12.4f}   paper {printed:g}   {'reproduced' if agrees else 'DIFFERS'}")
    mean = rows[len(selected)]
    print(f"best tree of each fold, mean: {mean['storage_kb']:.0f} kB, {mean['cycles_per_read']:,.0f} cycles, "
          f"{mean['microjoule_per_read']:.2f} uJ, {mean['specimens_correct_1000_reads']:.1f}% and "
          f"{mean['specimens_correct_4000_reads']:.1f}% of the specimens (1,000 and 4,000 reads)")
    rates = {mhz: statistics.mean(r[f"reads_per_second_{mhz}mhz"] for r in selected) for mhz in CLOCKS_MHZ}
    ratio = statistics.mean(r[f"classifications_per_explanation_{PERMUTATIONS}"] for r in selected)
    print(f"averaging the folds' own rates instead: {rates[300]:,.0f} and {rates[850]:,.0f} reads per second, "
          f"{ratio:,.0f} classifications per explanation")

    if args.out:
        with open(args.out, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=header)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in ((k, row.get(k, "")) for k in header)})
        print("wrote", args.out)

    memory, seen = [], set()
    for row in selected:
        tree = tuple(row[level] for level in LEVELS)
        if tree not in seen:
            seen.add(tree)
            memory += memory_rows(row, shape)
    print("data memory of the routine, in bytes:")
    for item in memory:
        print(f"  {item['tree']:<32} {item['item']:<44} {item['bytes']:>7}   {item['assumption']}")
    if args.memory_out:
        with open(args.memory_out, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(memory[0].keys()))
            writer.writeheader()
            writer.writerows(memory)
        print("wrote", args.memory_out)


if __name__ == "__main__":
    main()
