#!/usr/bin/env python3
"""
Rows of the cross-network deletion table of the supplement (Table S3) from results/cross_deletion/*.json.

A row is the network whose output is measured (seed 0 at a precision); a column is the explanation used for the
order of removal: its own, or that of a separately trained model (other seeds) at a precision. A cell gives the
range of the median gain over random order over those models.

    python src/cross_deletion_table.py
"""
import json
import os

PRECISIONS = (32, 8, 4, 2, 1)


def cell(values):
    values = sorted(values)
    low, high = f"{values[0]:.2f}", f"{values[-1]:.2f}"
    return low if low == high else f"{low} to {high}"


def main():
    for a in PRECISIONS:
        path = f"results/cross_deletion/b{a}_f0_s0_h64x32.json"
        if not os.path.exists(path):
            print(f"% missing: {path}")
            continue
        d = json.load(open(path))
        own = d["own"]["gain_median"] if "own" in d else d[f"b{a}_f0_s0"]["gain_median"]
        cells = [f"{own:.2f}"]
        for p in PRECISIONS:
            gains = [d[k]["gain_median"] for k in d if k.startswith(f"b{p}_f0_s") and not k.endswith("_s0")]
            cells.append(cell(gains) if gains else "--")
        print(f"{a} bit & " + " & ".join(cells) + r" \\")


if __name__ == "__main__":
    main()
