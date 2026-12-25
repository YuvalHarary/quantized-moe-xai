#!/usr/bin/env bash
# Stability and cost of explanations for the fold-0, seed-0 trees of one model
# size, at every precision: sequencing errors and decision fragility
# (src/robustness.py) and the cheap explainers (src/cheap_explain.py).
#
#   TAG=_h64x32 scripts/l40_extras.sh        (TAG empty: the large reference tree)
set -euo pipefail
TAG="${TAG:-}"
READS="${READS:-468}"
mkdir -p "results/robustness$TAG" "results/cheap$TAG"
for b in 32 8 4 2 1; do
    name="gtype-family-species_b${b}_f0_s0${TAG}"
    ref="results/attribution${TAG}/b${b}_f0_s0_p0.npz"
    [ -f "checkpoints/$name.pt" ] && [ -f "$ref" ] || { echo "skip $name"; continue; }
    [ -f "results/robustness$TAG/b${b}.json" ] || python src/robustness.py --checkpoint "checkpoints/$name.pt" \
        --reference "$ref" --reads "$READS" --out "results/robustness$TAG/b${b}.json" > /dev/null
    [ -f "results/cheap$TAG/b${b}.json" ] || python src/cheap_explain.py --checkpoint "checkpoints/$name.pt" \
        --reference "$ref" --reads "$READS" --out "results/cheap$TAG/b${b}.json" > /dev/null
    echo "extras$TAG: b$b done at $(date +%H:%M)"
done
