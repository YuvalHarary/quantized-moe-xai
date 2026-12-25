#!/bin/bash
# Fold 0: everything the explainability analysis needs, in priority order.
#
#   1. per-read evaluation and attribution of the seed-0 networks
#   2. two more training seeds at 32 bit and 1 bit, then at 8, 4 and 2 bit,
#      each followed by its evaluation and attribution
#
# Seeds 1 and 2 give the noise floor: how much two trainings of the same
# network differ in their explanations. Runs on the L40 inside an existing GPU
# allocation (srun --jobid=<ladder job> --overlap) or as a job of its own.
# Every step is skipped when its output exists, so the script can be restarted.
export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
export PATH=/path/to/envs/qx/bin:$PATH
cd /path/to/quantized-moe-xai
PERMS="${PERMS:-512}"
READS="${READS:-8}"
mkdir -p results/eval results/attribution logs/xai

analyse() {  # analyse <bits> <seed>
    local name="b$1_f0_s$2" ckpt="checkpoints/gtype-family-species_b$1_f0_s$2.pt"
    # A seed-0 network may still be training in the ladder job: wait for it.
    while [ ! -f "$ckpt" ] || [ ! -f "results/runs/gtype-family-species_${name}.json" ]; do sleep 30; done
    [ -f "results/eval/${name}.npz" ] || python src/evaluate_tree.py --checkpoint "$ckpt" \
        --out "results/eval/${name}.npz" > "logs/xai/eval_${name}.log" 2>&1
    [ -f "results/attribution/${name}_p0.npz" ] || python src/explain.py --checkpoint "$ckpt" \
        --reads_per_leaf "$READS" --permutations "$PERMS" --perm_seed 0 \
        --out "results/attribution/${name}_p0.npz" > "logs/xai/explain_${name}.log" 2>&1
    echo "analysed ${name} at $(date +%H:%M)"
}

train() {  # train <bits> <seed>
    local name="b$1_f0_s$2"
    [ -f "results/runs/gtype-family-species_${name}.json" ] || python src/train_tree.py --bits "$1" --fold 0 \
        --seed "$2" --steps 9000 --eval_every 1000 --stacked > "logs/xai/train_${name}.log" 2>&1
    echo "trained ${name} at $(date +%H:%M)"
}

for bits in 32 8 4; do analyse $bits 0; done
for seed in 1 2; do for bits in 32 1; do train $bits $seed; analyse $bits $seed; done; done
train 2 0        # its ladder run stopped on a consistency check that was too strict
for bits in 2 1; do analyse $bits 0; done
# Extra seeds at the intermediate precisions; skipped with EXTRA_SEEDS=0.
if [ "${EXTRA_SEEDS:-1}" = 1 ]; then
    for seed in 1 2; do for bits in 8 4 2; do train $bits $seed; analyse $bits $seed; done; done
fi
echo "FOLD0_XAI_DONE at $(date +%H:%M)"
