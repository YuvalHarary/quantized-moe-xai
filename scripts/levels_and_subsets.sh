#!/bin/bash
# Interval of the 4-bit difference for each level of the tree, and for random draws of three models of each precision.
cd /path/to/quantized-moe-xai
A=results/attribution_h64x32; M=src/agreement_models.py; O=results/agreement_levels; mkdir -p $O; rm -f $O/*
for f in 0 1; do
  for l in 0 1 2; do
    python $M $A/b32_f${f}_s*_p0.npz $A/b4_f${f}_s*_p0.npz --level $l --label "fold $f, 4 bit, level $l" --out $O/lvl_${f}_${l}.csv > $O/lvl_${f}_${l}.txt 2>&1 &
  done
  python $M $A/b32_f${f}_s*_p0.npz $A/b4_f${f}_s*_p0.npz --subsets 200 --label "fold $f, 4 bit" --out $O/sub_${f}.csv > $O/sub_${f}.txt 2>&1 &
done
wait
cat $O/lvl_*.csv | grep -v "^label" > /dev/null
python - <<PY
import csv, glob
rows = []
for f in sorted(glob.glob("$O/lvl_*.csv")): rows += list(csv.DictReader(open(f)))
with open("results/agreement_levels.csv", "w", newline="") as h:
    w = csv.DictWriter(h, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
PY
grep -h "draws of three" $O/sub_*.txt
