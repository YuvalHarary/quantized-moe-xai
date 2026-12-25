#!/bin/bash
# Reproduce the core experiment on one machine: the main model (64 x 32 hidden units) at 32 and 4 bit,
# two training seeds each, on fold 0; per-read evaluation; Shapley attribution; agreement between the
# explanations of the four networks: the retraining baseline (32 bit against 32 bit, different seeds) and
# the 4-bit against 32-bit agreement with a bootstrap interval for the difference. Two seeds give a rough picture
# only; the paper uses seven per precision (SEEDS="0 1 2 3 4 5 6").
#
# Needs the dataset (README, "Reproducing the results", step 1) and one GPU with about 16 GB.
# A tree trains in 3 to 15 minutes. Every step is skipped when its output exists, so the script can be restarted.
# Everything is written under $OUT (default: replication/, not tracked by git), so the result tables of the
# paper in results/ are never overwritten.
#
# Usage:   bash scripts/replicate_main_model.sh
# Options (environment):  BITS="32 4"  SEEDS="0 1"  FOLD=0  PERMS=512  READS=8  STEPS=9000  EVAL_EVERY=1000
#                         OUT=replication  PYTHON=python
# A quick check that everything runs:  STEPS=200 EVAL_EVERY=100 PERMS=8 READS=1 bash scripts/replicate_main_model.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1

PYTHON="${PYTHON:-python}"
BITS="${BITS:-32 4}"
SEEDS="${SEEDS:-0 1}"
FOLD="${FOLD:-0}"
PERMS="${PERMS:-512}"     # the paper uses 512; 32 permutations are enough to see the contrast and cost 16 times less
READS="${READS:-8}"       # explained reads per species
STEPS="${STEPS:-9000}"
EVAL_EVERY="${EVAL_EVERY:-1000}"
OUT="${OUT:-replication}"
TAG=_h64x32
C="$OUT/checkpoints"; R="$OUT/runs"; E="$OUT/eval"; A="$OUT/attribution"
mkdir -p "$C" "$R" "$E" "$A"

for seed in $SEEDS; do
  for bits in $BITS; do
    name="b${bits}_f${FOLD}_s${seed}"
    ckpt="$C/gtype-family-species_${name}${TAG}.pt"
    [ -f "$ckpt" ] || "$PYTHON" src/train_tree.py --bits "$bits" --fold "$FOLD" --seed "$seed" \
        --hidden 64 32 --tag "$TAG" --steps "$STEPS" --eval_every "$EVAL_EVERY" --stacked \
        --out_dir "$R" --checkpoint_dir "$C"
    [ -f "$E/${name}.npz" ] || "$PYTHON" src/evaluate_tree.py --checkpoint "$ckpt" --out "$E/${name}.npz"
    [ -f "$A/${name}_p0.npz" ] || "$PYTHON" src/explain.py --checkpoint "$ckpt" \
        --reads_per_leaf "$READS" --permutations "$PERMS" --perm_seed 0 --out "$A/${name}_p0.npz"
  done
done

"$PYTHON" src/analyse_eval.py "$E"/b*_f${FOLD}_s*.npz --out_dir "$E/analysis_f${FOLD}"
"$PYTHON" src/analyse_attribution.py "$A"/b*_f${FOLD}_s*_p0.npz --out_dir "$A/analysis_f${FOLD}" \
    --checkpoint_for_names "$C/gtype-family-species_b32_f${FOLD}_s0${TAG}.pt"
"$PYTHON" src/agreement_pairs.py "$A"/b*_f${FOLD}_s*_p0.npz --out "$OUT/agreement_f${FOLD}.csv"
echo
echo "Accuracy and gating:                                      $E/analysis_f${FOLD}/gating.csv"
echo "Agreement between precisions and the retraining baseline: $OUT/agreement_f${FOLD}.csv"
echo "Faithfulness, concentration, per-pair agreement:          $A/analysis_f${FOLD}/"
echo "Energy and cycle counts (no GPU needed):                  $PYTHON src/energy_model.py"
