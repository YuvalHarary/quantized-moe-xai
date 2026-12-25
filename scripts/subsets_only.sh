#!/bin/bash
cd /path/to/quantized-moe-xai
A=results/attribution_h64x32; M=src/agreement_models.py; O=results/agreement_levels
for f in 0 1; do python $M $A/b32_f${f}_s*_p0.npz $A/b4_f${f}_s*_p0.npz --subsets 200 --label "fold $f, 4 bit" --out $O/sub_${f}.csv > $O/sub_${f}.txt 2>&1 & done
wait; grep -h "draws of three" $O/sub_*.txt
