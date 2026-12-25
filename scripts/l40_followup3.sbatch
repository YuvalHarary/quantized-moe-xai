#!/bin/bash
#SBATCH --job-name=qx-followup3
#SBATCH --partition=L40-4h
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --chdir=/path/to/quantized-moe-xai
#SBATCH --output=/path/to/quantized-moe-xai/logs/%x_%j.out
# After the third review wave:
#  (1) explanations of the predicted species for the new seeds 3 to 6 at 32 and 4 bit on fold 0 (seven models, as for the true species);
#  (2) integer-only check of the main model at 8, 2 and 1 bit;
#  (3) Kraken2 version string.
export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
export PATH=/path/to/envs/qx/bin:/path/to/envs/bio/bin:$PATH
cd /path/to/quantized-moe-xai
P=checkpoints/gtype-family-species
mkdir -p results/attribution_h64x32pred results/integer logs/followup
for seed in 3 4 5 6; do for bits in 32 4; do
  out=results/attribution_h64x32pred/b${bits}_f0_s${seed}_p0.npz
  [ -f $out ] || python src/explain.py --checkpoint ${P}_b${bits}_f0_s${seed}_h64x32.pt --target predicted --reads_per_leaf 8 \
      --permutations 512 --perm_seed 0 --out $out > logs/followup/pred_b${bits}_s${seed}.log 2>&1 || echo "FAILED pred $bits $seed"
done; done
for bits in 8 2 1; do
  [ -f results/integer/b${bits}_f0_s0_h64x32.json ] || python src/integer_reference.py --checkpoint ${P}_b${bits}_f0_s0_h64x32.pt \
      --out results/integer/b${bits}_f0_s0_h64x32.json > logs/followup/integer_b${bits}.log 2>&1 || echo "FAILED integer $bits"
done
kraken2 --version > results/kraken2_version.txt 2>&1 || echo "no kraken2 binary" >> results/kraken2_version.txt
echo "FOLLOWUP3_DONE at $(date +%H:%M)"
