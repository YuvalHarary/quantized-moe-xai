#!/usr/bin/env python3
"""
Difference of the agreement of two precisions from a baseline matched to the precision.

The retraining baseline of the paper is the agreement of two 32-bit models that differ only in their seed. Two
models of a lower precision agree with each other more than that (0.41 at 4 bits, 0.58 at 1 bit; Table 4), so the
32-bit baseline may be too low a reference for the agreement between a quantized and a 32-bit model. This script
compares A(32, b) with the geometric mean of the two same-precision agreements, sqrt(A(32,32) * A(b,b)), using the
pair tables written by src/agreement_pairs.py (results/agreement_pairs/simulated_f{0,1}.csv, three models per
precision, different seeds). It gives point values; the intervals need the per-read agreements of the models.

    python src/matched_baseline.py --out results/matched_baseline.csv
"""

import argparse
import csv
import math
import os

PAIRS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "agreement_pairs")


def agreement(path, bits_a, bits_b):
    for row in csv.DictReader(open(path)):
        if row["seeds"].startswith("different") and (row["bits_a"], row["bits_b"]) == (str(bits_a), str(bits_b)):
            return float(row["agreement"])
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    rows = []
    for fold in (0, 1):
        path = os.path.join(PAIRS, f"simulated_f{fold}.csv")
        base = agreement(path, 32, 32)
        for bits in (8, 4, 2, 1):
            same, cross = agreement(path, bits, bits), agreement(path, 32, bits)
            if same is None or cross is None:
                continue
            matched = math.sqrt(base * same)
            rows.append({"fold": fold, "bits": bits, "A_32_32": base, "A_b_b": same, "A_32_b": cross,
                         "difference_from_32bit_baseline": cross - base, "matched_baseline": matched,
                         "difference_from_matched_baseline": cross - matched})
    keys = list(rows[0])
    for r in rows:
        print("fold %d  %d bit: A(32,32)=%.3f A(b,b)=%.3f A(32,b)=%.3f  difference %+.3f from the 32-bit baseline, %+.3f from the matched baseline %.3f"
              % (r["fold"], r["bits"], r["A_32_32"], r["A_b_b"], r["A_32_b"], r["difference_from_32bit_baseline"],
                 r["difference_from_matched_baseline"], r["matched_baseline"]))
    if args.out:
        with open(args.out, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=keys)
            writer.writeheader()
            writer.writerows([{k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])


if __name__ == "__main__":
    main()
