#!/bin/bash
#SBATCH --job-name=qx-rigor
#SBATCH --partition=L40-4h
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --chdir=/path/to/quantized-moe-xai
#SBATCH --output=/path/to/quantized-moe-xai/logs/%x_%j.out
# Two checks of the explanation results of the main model (64 x 32 units).
#  (1) Noise of the estimator at every precision: the reference attribution
#      (512 permutations) of fold 0, seed 0 is computed a second time with
#      other permutations (--perm_seed 1), to be compared with the first.
#  (2) The noise-floor analysis on a second fold: seeds 1 and 2 are trained on
#      fold 1 at 32, 4 and 1 bit, the three seeds are attributed, and the
#      agreement tables are computed as for fold 0.
# Skips what exists.
export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
export PATH=/path/to/envs/qx/bin:$PATH
cd /path/to/quantized-moe-xai
P=checkpoints/gtype-family-species
A=results/attribution_h64x32
mkdir -p logs/rigor
(
  for bits in 32 8 4 2 1; do
      [ -f $A/b${bits}_f0_s0_p1.npz ] || python src/explain.py --checkpoint ${P}_b${bits}_f0_s0_h64x32.pt --reads_per_leaf 8 \
          --permutations 512 --perm_seed 1 --out $A/b${bits}_f0_s0_p1.npz > logs/rigor/explain_b${bits}_p1.log 2>&1 || echo "FAILED p1 $bits"
  done
  echo "estimator noise done at $(date +%H:%M)"
) &
(
  for seed in 1 2; do for bits in 32 4 1; do
      name=b${bits}_f1_s${seed}_h64x32
      [ -f results/runs/gtype-family-species_${name}.json ] || python src/train_tree.py --bits $bits --fold 1 --seed $seed --steps 9000 \
          --eval_every 1000 --stacked --hidden 64 32 --tag _h64x32 > logs/rigor/train_${name}.log 2>&1 || echo "FAILED train $name"
  done; done
  for seed in 0 1 2; do for bits in 32 4 1; do
      [ -f $A/b${bits}_f1_s${seed}_p0.npz ] || python src/explain.py --checkpoint ${P}_b${bits}_f1_s${seed}_h64x32.pt --reads_per_leaf 8 \
          --permutations 512 --perm_seed 0 --out $A/b${bits}_f1_s${seed}_p0.npz > logs/rigor/explain_b${bits}_f1_s${seed}.log 2>&1 || echo "FAILED explain f1 $bits $seed"
  done; done
  python src/analyse_attribution.py $A/b*_f1_s*_p0.npz --out_dir $A/analysis_f1 \
      --checkpoint_for_names ${P}_b32_f0_s0.pt > logs/rigor/analyse_f1.log 2>&1 || echo "FAILED analysis f1"
  echo "second fold done at $(date +%H:%M)"
) &
wait
echo "RIGOR_DONE at $(date +%H:%M)"
