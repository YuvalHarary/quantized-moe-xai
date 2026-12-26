#!/usr/bin/env python3
"""
Recompute the cycle, energy and speed columns of results/compose/f*.csv from the cycle costs of src/energy_model.py.

src/compose_tree.py evaluates every combination of trained trees on a GPU and writes, beside the accuracies, the
cycles per read of each combination with the cycle costs in force when it ran. When a cycle cost changes, this script
brings those three columns up to date without the GPU; the accuracies and the storage are left as they are. With
--check it changes nothing and reports the largest difference between the stored and the recomputed cycles.

    python src/recost_compose.py            # rewrite results/compose/f0.csv to f4.csv
    python src/recost_compose.py --check
"""

import argparse
import csv
import glob
import os

from compose_budgets import DEFAULT_DIR
from energy_model import CLOCK_HZ, COST, PJ_PER_CYCLE, cycles_of, network_operations

CLASSES = (5, 5.6, 10.6)        # classes of the network a read meets at each level, as in src/compose_tree.py


def level_cycles(tag, classes):
    size, bits = tag.split("@")
    hidden = [] if size == "linear" else [int(v) for v in size.split("x")]
    bits = min(int(bits), 8)    # a 32-bit network is counted with the 8-bit routine, as in src/compose_tree.py
    return cycles_of(network_operations(hidden, classes, bits), bits) - COST["encode"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default=DEFAULT_DIR)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for path in sorted(glob.glob(os.path.join(args.dir, "f[0-9].csv"))):
        with open(path) as handle:
            reader = csv.DictReader(handle)
            fields, rows = reader.fieldnames, list(reader)
        cache, largest, changed = {}, 0.0, 0
        for row in rows:
            cycles = COST["encode"]
            for tag, classes in zip((row["root"], row["family"], row["species"]), CLASSES):
                if (tag, classes) not in cache:
                    cache[(tag, classes)] = level_cycles(tag, classes)
                cycles += cache[(tag, classes)]
            largest = max(largest, abs(cycles - float(row["cycles"])))
            changed += round(cycles) != int(row["cycles"])
            row["cycles"] = round(cycles)
            row["microjoule"] = round(cycles * PJ_PER_CYCLE * 1e-6, 5)
            row["reads_per_second"] = round(CLOCK_HZ / cycles, 5)
        print(f"{path}: {len(rows)} combinations, {changed} with other cycles, largest difference {largest:.1f}")
        if not args.check:
            with open(path, "w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)


if __name__ == "__main__":
    main()
