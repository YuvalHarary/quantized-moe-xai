#!/usr/bin/env bash
# Everything measured on one composed tree (src/compose_checkpoint.py), fold 0:
# per-read evaluation, reference attribution, reject root, stability and the
# cheap explainers. Skips what exists.
#   TAG=_c192 BITS=4 SEED=0 scripts/l40_composed.sh
set -uo pipefail
TAG="${TAG:?tag}"; BITS="${BITS:-4}"; SEED="${SEED:-0}"
name="b${BITS}_f0_s${SEED}"
ckpt="checkpoints/gtype-family-species_${name}${TAG}.pt"
mkdir -p "results/eval${TAG}" "results/attribution${TAG}" "results/robustness${TAG}" "results/cheap${TAG}" "logs/model${TAG}"
L="logs/model${TAG}"
[ -f "results/eval${TAG}/${name}.npz" ] || python src/evaluate_tree.py --checkpoint "$ckpt" \
    --out "results/eval${TAG}/${name}.npz" > "$L/eval_${name}.log" 2>&1 || echo "FAILED evaluate"
[ -f "results/attribution${TAG}/${name}_p0.npz" ] || python src/explain.py --checkpoint "$ckpt" --reads_per_leaf 8 \
    --permutations 512 --perm_seed 0 --out "results/attribution${TAG}/${name}_p0.npz" > "$L/explain_${name}.log" 2>&1 || echo "FAILED explain"
[ -f "results/reject/${name}${TAG}.json" ] || python src/reject_root.py --checkpoint "$ckpt" \
    --out "results/reject/${name}${TAG}.json" > "$L/reject_${name}.log" 2>&1 || echo "FAILED reject"
ref="results/attribution${TAG}/${name}_p0.npz"
[ -f "results/robustness${TAG}/${name}.json" ] || python src/robustness.py --checkpoint "$ckpt" --reference "$ref" \
    --out "results/robustness${TAG}/${name}.json" > "$L/robustness_${name}.log" 2>&1 || echo "FAILED robustness"
[ -f "results/cheap${TAG}/${name}.json" ] || python src/cheap_explain.py --checkpoint "$ckpt" --reference "$ref" \
    --out "results/cheap${TAG}/${name}.json" > "$L/cheap_${name}.log" 2>&1 || echo "FAILED cheap"
echo "COMPOSED${TAG} ${name} done at $(date +%H:%M)"
