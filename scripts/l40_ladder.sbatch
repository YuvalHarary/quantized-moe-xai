#!/bin/bash
#SBATCH --job-name=qx-ladder
#SBATCH --partition=L40-12h
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --chdir=/path/to/quantized-moe-xai
#SBATCH --output=/path/to/quantized-moe-xai/logs/%x_%j.out
# The precision ladder: every bit width on every fold.
#
# Each run trains all classifiers of the tree as one stacked network
# (--stacked), which loads the GPU fully on its own, so runs go one at a time.
# Measured on the L40S at 9,000 steps and batch 4,096: about 10 minutes at
# 32 bit, 12 at 1 bit and 16 at 8, 4 and 2 bit.
#
#   sbatch scripts/l40_ladder.sbatch
#   sbatch --export=ALL,SEEDS="1 2",FOLDS="0",BITS="32 1" scripts/l40_ladder.sbatch
export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
export PATH=/path/to/envs/qx/bin:$PATH
PARALLEL="${PARALLEL:-1}"
BITS="${BITS:-32 8 4 2 1}"
FOLDS="${FOLDS:-0 1 2 3 4}"
SEEDS="${SEEDS:-0}"
STEPS="${STEPS:-9000}"
EXTRA="${EXTRA:---stacked --eval_every 1000}"
TAG="${TAG:-}"
mkdir -p logs/runs
started=$(date +%s)
for seed in $SEEDS; do for fold in $FOLDS; do for bits in $BITS; do
    echo "$bits $fold $seed"
done; done; done | xargs -P "$PARALLEL" -L 1 bash -c '
    name="b$0_f$1_s$2'"$TAG"'"
    if [ -f "results/runs/gtype-family-species_${name}.json" ]; then echo "skip $name"; exit 0; fi
    t0=$(date +%s)
    python src/train_tree.py --bits "$0" --fold "$1" --seed "$2" --steps '"$STEPS"' '"$EXTRA"' --tag "'"$TAG"'" \
        > "logs/runs/${name}.log" 2>&1 && echo "done $name in $(( $(date +%s) - t0 )) s" \
        || echo "FAILED $name (see logs/runs/${name}.log)"'
echo "ALL_DONE in $(( $(date +%s) - started )) s"
