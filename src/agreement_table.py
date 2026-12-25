#!/usr/bin/env python3
"""
LaTeX rows for the differences from the retraining baseline at 512 permutations, from results/agreement_models.csv
(src/agreement_models.py). A cell is the difference with its 95% interval over models and species (or runs). The
four columns printed are: fold 0 and fold 1 (first block of Table 5 of the paper), then the predicted species on
fold 0 and the sequenced reads (Table S2 of the supplement). The other blocks of Table 5 (128, 32 and 8
permutations; matched baseline) and Table S18 come from results/agreement_budget/ (src/matched_baseline.py,
src/agreement_jackknife.py).

    python src/agreement_table.py
"""
import csv


def fmt(x):
    s = f"{abs(x):.3f}"
    return f"$-{s}$" if x < 0 else s


def cell(row, kind="both"):
    d, lo, hi = float(row["difference"]), float(row[f"{kind}_low"]), float(row[f"{kind}_high"])
    return f"{fmt(d)} ({fmt(lo)}, {fmt(hi)})"


def main():
    rows = {r["label"]: r for r in csv.DictReader(open("results/agreement_models.csv"))}
    for label, r in rows.items():
        print(f"% {label}: models {r['models_a']}/{r['models_b']}, clusters {r['clusters']}, baseline {float(r['baseline']):.3f}, "
              f"difference {float(r['difference']):+.4f}; reads-fixed intervals: clusters ({float(r['clusters_low']):+.3f}, {float(r['clusters_high']):+.3f}), "
              f"models ({float(r['models_low']):+.3f}, {float(r['models_high']):+.3f}), both ({float(r['both_low']):+.3f}, {float(r['both_high']):+.3f})")
    print()
    print("% columns: fold 0 | fold 1 (Table 5, first block) | predicted species, fold 0 | sequenced reads (Table S2)")
    for bits in (8, 4, 2, 1):
        cells = []
        for setting in ("fold 0", "fold 1", "predicted species, fold 0", "sequenced"):
            key = f"{setting}, {bits} bit"
            cells.append(cell(rows[key]) if key in rows else "--")
        print(f"{bits} bit & " + " & ".join(cells) + r" \\")


if __name__ == "__main__":
    main()
