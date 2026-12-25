#!/usr/bin/env python3
"""
Best tree within a memory budget (Table S8 of the supplement).

Reads the combinations written by src/compose_tree.py (results/compose/f0.csv
to f4.csv), keeps for each budget the combinations whose weights take at most
that many kilobytes (1 kB = 1000 bytes), selects the one with the highest
per-specimen accuracy on the validation fold (ties broken toward the larger
storage), and reports its accuracy on the test fold: mean and standard
deviation over the five folds, with the three levels chosen separately and
with one size and precision at all three ("uniform"). The energy per read and
the storage are those of the selected trees.

With --min_bits 4, only trees whose three levels all have at least 4 bits are
considered (Section 8.1 of the paper and Section S5: none fits within 96 kB);
a budget without such a tree is left out.

Needs only the CSV files; no GPU and no data.

    python src/compose_budgets.py --out results/compose_budgets.csv
    python src/compose_budgets.py --min_bits 4 --budgets 96,192 --out results/compose_budgets_min4.csv
"""

import argparse
import csv
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DIR = os.path.join(HERE, "..", "results", "compose")


def bits_of(row):
    """The lowest precision among the three levels of a combination ("64x32@4" -> 4)."""
    return min(int(row[level].split("@")[1]) for level in ("root", "family", "species"))


def best(rows, budget, uniform_only=False):
    """The combination with the best validation accuracy per specimen within the budget; None if none fits."""
    ok = [r for r in rows if float(r["storage_kb"]) <= budget and (r["uniform"] == "1" or not uniform_only)]
    return max(ok, key=lambda r: (float(r["val_specimen"]), float(r["storage_kb"]))) if ok else None


def mean_sd(values):
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default=DEFAULT_DIR, help="folder with f0.csv to f4.csv from compose_tree.py")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--budgets", default="64,96,128,192,512,1024,2048", help="weights, in kB")
    parser.add_argument("--min_bits", type=int, default=1, help="consider only trees with at least this precision at every level")
    parser.add_argument("--out", default=None, help="write the table as CSV")
    args = parser.parse_args()

    tables = {}
    for fold in args.folds.split(","):
        with open(os.path.join(args.dir, f"f{fold}.csv"), newline="") as handle:
            tables[fold] = [r for r in csv.DictReader(handle) if bits_of(r) >= args.min_bits]

    header = ["budget_kb", "separate_mean", "separate_sd", "uniform_mean", "uniform_sd",
              "microjoule_per_read", "storage_kb_mean", "storage_kb_max"]
    out = []
    for budget in (float(b) for b in args.budgets.split(",")):
        separate = [best(rows, budget) for rows in tables.values()]
        uniform = [best(rows, budget, uniform_only=True) for rows in tables.values()]
        if None in separate or None in uniform:
            smallest = min(float(r["storage_kb"]) for rows in tables.values() for r in rows)
            print(f"{budget:g} kB: no tree with at least {args.min_bits} bits at every level on some fold "
                  f"(the smallest takes {smallest:.0f} kB)")
            continue
        s_mean, s_sd = mean_sd([100 * float(r["test_specimen"]) for r in separate])
        u_mean, u_sd = mean_sd([100 * float(r["test_specimen"]) for r in uniform])
        storage = [float(r["storage_kb"]) for r in separate]
        out.append([f"{budget:g}", f"{s_mean:.1f}", f"{s_sd:.1f}", f"{u_mean:.1f}", f"{u_sd:.1f}",
                    f"{statistics.mean(float(r['microjoule']) for r in separate):.2f}",
                    f"{statistics.mean(storage):.0f}", f"{max(storage):.0f}"])

    print(f"{'budget':>7} {'separate (%)':>14} {'uniform (%)':>14} {'uJ/read':>8} {'kB mean':>8} {'kB max':>7}")
    for row in out:
        print(f"{row[0]:>7} {row[1] + ' +- ' + row[2]:>14} {row[3] + ' +- ' + row[4]:>14} {row[5]:>8} {row[6]:>8} {row[7]:>7}")
    if args.out:
        with open(args.out, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(out)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
