#!/bin/bash
# Width sweep: how small can the tree's networks be made?
# Each run trains the 30-network tree with the given hidden sizes at the given
# bit widths (default: fold 0, seed 0, at 32, 4 and 1 bit), then writes its
# exact per-read evaluation. Skips what exists.
#   SIZES="linear 32x32" BITS="8 4 2 1" FOLDS="1 2 3 4" SEEDS=0 bash scripts/l40_size_sweep.sh
export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
export PATH=/path/to/envs/qx/bin:$PATH
cd /path/to/quantized-moe-xai
mkdir -p logs/size results/eval_size
SIZES="${SIZES:-128x64 64x32 32x32 256x64 512x128}"
BITS="${BITS:-32 4 1}"
FOLDS="${FOLDS:-0}"
SEEDS="${SEEDS:-0}"
for fold in $FOLDS; do for seed in $SEEDS; do for size in $SIZES; do for bits in $BITS; do
    name="b${bits}_f${fold}_s${seed}_h${size}"
    if [ ! -f "results/runs/gtype-family-species_${name}.json" ]; then
        t0=$(date +%s)
        # "linear" is the tree with no hidden layer: one linear classifier per node.
        if [ "$size" = linear ]; then hidden=0; else hidden="${size/x/ }"; fi
        python src/train_tree.py --bits "$bits" --fold "$fold" --seed "$seed" --steps 9000 --eval_every 1000 --stacked \
            --hidden $hidden --tag "_h${size}" > "logs/size/train_${name}.log" 2>&1 \
            && echo "trained ${name} in $(( $(date +%s) - t0 )) s" || echo "FAILED ${name}"
    fi
    [ -f "results/eval_size/${name}.npz" ] || python src/evaluate_tree.py \
        --checkpoint "checkpoints/gtype-family-species_${name}.pt" --out "results/eval_size/${name}.npz" \
        > "logs/size/eval_${name}.log" 2>&1
done; done; done; done
echo "SIZE_SWEEP_DONE at $(date +%H:%M)"
