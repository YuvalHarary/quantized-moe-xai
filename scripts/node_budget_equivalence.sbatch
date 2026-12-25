#!/bin/bash
#SBATCH --job-name=qx-budget
#SBATCH --partition=L40-4h
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:30:00
#SBATCH --chdir=/path/to/quantized-moe-xai
#SBATCH --output=/path/to/quantized-moe-xai/logs/%x_%j.out
# Equivalence of 4-bit and 32-bit explanations at the number of permutations a node can afford.
#
# The seven 32-bit and seven 4-bit main models of folds 0 and 1 explain the same 1,872 reads as in results/attribution_h64x32/
# (8 per species, read seed 0) with 8, 32 and 128 permutations instead of 512. Every model has its own permutation seed,
# because a node draws its own permutations; with the shared seed 0 of the 512-permutation records the models would be
# estimated along the same orderings, which flatters the agreement at a small budget.
#   then: src/agreement_models.py --any_perm_seed  (difference of the 4-bit versus 32-bit agreement from the baseline at the same budget)
# Every step skips what exists, so the script can be started again.
export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
export PATH=/path/to/envs/qx/bin:/path/to/envs/bio/bin:$PATH
cd /path/to/quantized-moe-xai
P=checkpoints/gtype-family-species
O=results/attribution_h64x32_budget
mkdir -p $O logs/budget results/agreement_budget

job() {   # job fold bits seed budget
    local fold=$1 bits=$2 seed=$3 budget=$4
    local out=$O/b${bits}_f${fold}_s${seed}_P${budget}.npz
    [ -f "$out" ] && return 0
    local pseed=$((1000 * budget + 100 * fold + 10 * seed + (bits == 4 ? 1 : 0) + 1))
    python src/explain.py --checkpoint ${P}_b${bits}_f${fold}_s${seed}_h64x32.pt --reads_per_leaf 8 --read_seed 0 \
        --permutations $budget --perm_seed $pseed --out $out > logs/budget/b${bits}_f${fold}_s${seed}_P${budget}.log 2>&1 \
        || echo "FAILED $bits f$fold s$seed P$budget"
}
export -f job; export P O

for budget in 8 32 128; do
  for fold in 0 1; do for seed in 0 1 2 3 4 5 6; do for bits in 32 4; do
      echo "$fold $bits $seed $budget"
  done; done; done
done | xargs -P 4 -L 1 bash -c 'job $0 $1 $2 $3'

for budget in 8 32 128; do
  for fold in 0 1; do
    python src/agreement_models.py $O/b{32,4}_f${fold}_s*_P${budget}.npz --any_perm_seed --arm_a 32 --arm_b 4 \
        --label "fold ${fold}, 4 bit, ${budget} permutations" --out results/agreement_budget/agreement_models_budget.csv \
        > logs/budget/agree_f${fold}_P${budget}.log 2>&1 || echo "FAILED agreement f$fold P$budget"
  done
done
echo "BUDGET_DONE at $(date +%H:%M)"
