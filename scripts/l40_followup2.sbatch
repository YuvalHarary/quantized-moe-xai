#!/bin/bash
#SBATCH --job-name=qx-followup2
#SBATCH --partition=L40-12h
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --chdir=/path/to/quantized-moe-xai
#SBATCH --output=/path/to/quantized-moe-xai/logs/%x_%j.out
# After scripts/l40_followup.sbatch:
#  (1) Attributions of the sequenced reads for the new seeds 3 to 6 at 32 and 4 bit (fold 0), so that the sequenced
#      reads have the same number of models as the simulated ones.
#  (2) Cross-network deletion for the 8-bit and 2-bit networks (rows of Table S3 of the supplement).
#  (3) The interval over models and species or runs, with seeds 0 to 6 and with seeds 0 to 2.
# Skips what exists.
export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
export PATH=/path/to/envs/qx/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/quantized-moe-xai
P=checkpoints/gtype-family-species
A=results/attribution_h64x32
mkdir -p logs/followup results/cross_deletion results/attribution_real

for seed in 3 4 5 6; do for bits in 32 4; do
  out=results/attribution_real/b${bits}_f0_s${seed}_p0.npz
  [ -f $out ] || python src/real_explain.py --checkpoint ${P}_b${bits}_f0_s${seed}_h64x32.pt --out $out \
      > logs/followup/real_b${bits}_s${seed}.log 2>&1 || echo "FAILED real b${bits} s${seed}"
done; done

for target in b8_f0_s0 b2_f0_s0; do
  [ -f results/cross_deletion/${target}_h64x32.json ] && continue
  others=""
  for o in b32_f0_s0 b32_f0_s1 b32_f0_s2 b8_f0_s0 b8_f0_s1 b8_f0_s2 b4_f0_s0 b4_f0_s1 b4_f0_s2 b2_f0_s0 b2_f0_s1 b2_f0_s2 b1_f0_s0 b1_f0_s1 b1_f0_s2; do
      [ "$o" = "$target" ] && others="$others own=$A/${o}_p0.npz" || others="$others $o=$A/${o}_p0.npz"
  done
  python src/cross_deletion.py --checkpoint ${P}_${target}_h64x32.pt --explanations $others \
      --out results/cross_deletion/${target}_h64x32.json > logs/followup/cross_${target}.log 2>&1 || echo "FAILED cross $target"
done

rm -f results/agreement_models.csv
M=src/agreement_models.py
for fold in 0 1; do
  python $M $A/b32_f${fold}_s*_p0.npz $A/b4_f${fold}_s*_p0.npz --seeds 0 1 2 --label "fold $fold, 4 bit, 3 seeds" --out results/agreement_models.csv
  python $M $A/b32_f${fold}_s*_p0.npz $A/b4_f${fold}_s*_p0.npz --label "fold $fold, 4 bit" --out results/agreement_models.csv
  python $M $A/b32_f${fold}_s*_p0.npz $A/b1_f${fold}_s*_p0.npz --arm_b 1 --label "fold $fold, 1 bit" --out results/agreement_models.csv
done
for bits in 8 2; do
  python $M $A/b32_f0_s*_p0.npz $A/b${bits}_f0_s*_p0.npz --arm_b $bits --label "fold 0, $bits bit" --out results/agreement_models.csv
done
R=results/attribution_real
for bits in 4 8 2 1; do
  python $M $R/b32_f0_s*_p0.npz $R/b${bits}_f0_s*_p0.npz --arm_b $bits --label "sequenced, $bits bit" --out results/agreement_models.csv
done
python $M $R/b32_f0_s*_p0.npz $R/b4_f0_s*_p0.npz --seeds 0 1 2 --label "sequenced, 4 bit, 3 seeds" --out results/agreement_models.csv
for bits in 4 1; do
  python $M results/attribution_h64x32pred/b32_f0_s*_p0.npz results/attribution_h64x32pred/b${bits}_f0_s*_p0.npz --arm_b $bits \
      --same_call --label "predicted species, fold 0, $bits bit" --out results/agreement_models.csv
done
python src/thresholds_on_validation.py --out results/thresholds_val.csv > results/thresholds_val.txt
echo "FOLLOWUP2_DONE at $(date +%H:%M)"
