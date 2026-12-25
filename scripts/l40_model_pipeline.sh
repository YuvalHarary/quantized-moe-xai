#!/bin/bash
# Everything the paper needs for one model size, in priority order:
#   1. fold 0 at every bit width, three seeds (accuracy and the noise floor)
#   2. per-read evaluation and attribution of those fifteen networks
#   3. folds 1 to 4 at every bit width, with their evaluation
# Usage:  HIDDEN="64 32" TAG=_h64x32 bash scripts/l40_model_pipeline.sh
#         HIDDEN="64" TRUNK=128 TAG=_t128x64 bash scripts/l40_model_pipeline.sh
# Every step is skipped when its output exists, so the script can be restarted.
export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
export PATH=/path/to/envs/qx/bin:$PATH
cd /path/to/quantized-moe-xai
HIDDEN="${HIDDEN:?hidden sizes}"
TAG="${TAG:?tag}"
TRUNK="${TRUNK:-0}"
BITS="${BITS:-32 8 4 2 1}"
PERMS="${PERMS:-512}"
READS="${READS:-8}"
E="results/eval${TAG}"; A="results/attribution${TAG}"; L="logs/model${TAG}"
mkdir -p "$E" "$A" "$L"

train() {   # train <bits> <fold> <seed>
    local name="b$1_f$2_s$3${TAG}"
    [ -f "results/runs/gtype-family-species_${name}.json" ] || python src/train_tree.py --bits "$1" --fold "$2" \
        --seed "$3" --steps 9000 --eval_every 1000 --stacked --trunk "$TRUNK" --hidden $HIDDEN --tag "$TAG" \
        > "$L/train_${name}.log" 2>&1 || echo "FAILED train ${name}"
}
evaluate() {   # evaluate <bits> <fold> <seed>
    local name="b$1_f$2_s$3"
    [ -f "$E/${name}.npz" ] || python src/evaluate_tree.py --checkpoint "checkpoints/gtype-family-species_${name}${TAG}.pt" \
        --out "$E/${name}.npz" > "$L/eval_${name}.log" 2>&1 || echo "FAILED evaluate ${name}"
}
explain() {   # explain <bits> <seed>   (fold 0)
    local name="b$1_f0_s$2"
    [ -f "$A/${name}_p0.npz" ] || python src/explain.py --checkpoint "checkpoints/gtype-family-species_${name}${TAG}.pt" \
        --reads_per_leaf "$READS" --permutations "$PERMS" --perm_seed 0 --out "$A/${name}_p0.npz" \
        > "$L/explain_${name}.log" 2>&1 || echo "FAILED explain ${name}"
}

for seed in 0 1 2; do for bits in $BITS; do train $bits 0 $seed; evaluate $bits 0 $seed; explain $bits $seed; done
    echo "${TAG}: fold 0, seed $seed done at $(date +%H:%M)"; done
python src/analyse_attribution.py "$A"/b*_f0_s*_p0.npz --out_dir "$A/analysis_f0" \
    --checkpoint_for_names "checkpoints/gtype-family-species_b32_f0_s0${TAG}.pt" > "$L/analyse_attribution.log" 2>&1
python src/analyse_eval.py "$E"/b*_f0_s*.npz --out_dir "$E/analysis_f0" > "$L/analyse_eval.log" 2>&1
echo "${TAG}: fold-0 analysis done at $(date +%H:%M)"
for fold in 1 2 3 4; do for bits in $BITS; do train $bits $fold 0; evaluate $bits $fold 0; done
    echo "${TAG}: fold $fold done at $(date +%H:%M)"; done
echo "PIPELINE_DONE ${TAG} at $(date +%H:%M)"
