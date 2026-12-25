#!/bin/bash
#SBATCH --job-name=qx-linear
#SBATCH --partition=L40-4h
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --chdir=/path/to/quantized-moe-xai
#SBATCH --output=/path/to/quantized-moe-xai/logs/%x_%j.out
# Explanations of the 192 kB composed tree (root 32 x 32 at 4 bit, family
# networks 32 x 32 at 2 bit, linear species networks at 4 bit), fold 0:
#   * the noise floor: the same tree composed from three training seeds, and
#     its full-precision counterpart (the same widths at 32 bit) from three
#     seeds, so that agreement between the two can be set against agreement
#     between seeds;
#   * the exact attribution of the linear species networks against the
#     sampled one (src/exact_linear.py).
# Skips what exists.
export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
export PATH=/path/to/envs/qx/bin:$PATH
cd /path/to/quantized-moe-xai
P=checkpoints/gtype-family-species
mkdir -p logs/linear results/eval_c192 results/attribution_c192 results/exact_linear

# The 32-bit trees of the two widths exist for seed 0 only.
SIZES="32x32 linear" BITS=32 FOLDS=0 SEEDS="1 2" bash scripts/l40_size_sweep.sh > logs/linear/train.log 2>&1

for seed in 0 1 2; do
    [ -f ${P}_b4_f0_s${seed}_c192.pt ] || python src/compose_checkpoint.py --root ${P}_b4_f0_s${seed}_h32x32.pt \
        --family ${P}_b2_f0_s${seed}_h32x32.pt --species ${P}_b4_f0_s${seed}_hlinear.pt --tag _c192 || echo "FAILED compose 4 s$seed"
    [ -f ${P}_b32_f0_s${seed}_c192.pt ] || python src/compose_checkpoint.py --root ${P}_b32_f0_s${seed}_h32x32.pt \
        --family ${P}_b32_f0_s${seed}_h32x32.pt --species ${P}_b32_f0_s${seed}_hlinear.pt --tag _c192 || echo "FAILED compose 32 s$seed"
    for bits in 4 32; do
        name="b${bits}_f0_s${seed}"
        [ -f results/eval_c192/${name}.npz ] || python src/evaluate_tree.py --checkpoint ${P}_${name}_c192.pt \
            --out results/eval_c192/${name}.npz > logs/linear/eval_${name}.log 2>&1 || echo "FAILED evaluate ${name}"
        [ -f results/attribution_c192/${name}_p0.npz ] || python src/explain.py --checkpoint ${P}_${name}_c192.pt --reads_per_leaf 8 \
            --permutations 512 --perm_seed 0 --out results/attribution_c192/${name}_p0.npz > logs/linear/explain_${name}.log 2>&1 \
            || echo "FAILED explain ${name}"
        [ -f results/exact_linear/${name}_c192.json ] || python src/exact_linear.py --checkpoint ${P}_${name}_c192.pt \
            --attribution results/attribution_c192/${name}_p0.npz --out results/exact_linear/${name}_c192.json \
            > logs/linear/exact_${name}.log 2>&1 || echo "FAILED exact ${name}"
        echo "${name} done at $(date +%H:%M)"
    done
done
python src/analyse_attribution.py results/attribution_c192/b*_f0_s*_p0.npz --out_dir results/attribution_c192/analysis_f0 \
    --checkpoint_for_names ${P}_b32_f0_s0.pt > logs/linear/analyse.log 2>&1 || echo "FAILED analysis"
echo "LINEAR_DONE at $(date +%H:%M)"
