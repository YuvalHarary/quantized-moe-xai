#!/bin/bash
# Sweep of trees that share their first layer, on fold 0: how much accuracy
# does a model of a few tens of kilobytes keep? TRUNKS are the widths of the
# shared layer, HEADS the hidden width of each network's own part (0: none).
export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
export PATH=/path/to/envs/qx/bin:$PATH
cd /path/to/quantized-moe-xai
mkdir -p logs/size results/eval_size
TRUNKS="${TRUNKS:-64 128 256}"
HEADS="${HEADS:-0 32}"
BITS="${BITS:-32 4 2 1}"
for trunk in $TRUNKS; do for head in $HEADS; do for bits in $BITS; do
    name="b${bits}_f0_s0_t${trunk}x${head}"
    if [ ! -f "results/runs/gtype-family-species_${name}.json" ]; then
        t0=$(date +%s)
        python src/train_tree.py --bits "$bits" --fold 0 --seed 0 --steps 9000 --eval_every 1000 --stacked \
            --trunk "$trunk" --hidden "$head" --tag "_t${trunk}x${head}" > "logs/size/train_${name}.log" 2>&1 \
            && echo "trained ${name} in $(( $(date +%s) - t0 )) s" || echo "FAILED ${name}"
    fi
    [ -f "results/eval_size/${name}.npz" ] || python src/evaluate_tree.py \
        --checkpoint "checkpoints/gtype-family-species_${name}.pt" --out "results/eval_size/${name}.npz" \
        > "logs/size/eval_${name}.log" 2>&1
done; done; done
echo "TRUNK_SWEEP_DONE at $(date +%H:%M)"
