#!/bin/bash
#SBATCH -p L40-4h
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --chdir=/path/to/quantized-moe-xai
#SBATCH --output=/path/to/quantized-moe-xai/logs/round19_%j.log
# Round 19 of the review: the public sequencing runs through all seven 32-bit and seven 4-bit main models of fold 0.
export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
export PATH=/path/to/envs/qx/bin:/path/to/envs/bio/bin:$PATH
C=checkpoints/gtype-family-species
LIST=""
for b in 32 4; do for s in 0 1 2 3 4 5 6; do LIST="$LIST ${C}_b${b}_f0_s${s}_h64x32.pt"; done; done
python src/real_reads_aligned.py --checkpoints $LIST --device cuda \
    --out results/real_reads_aligned_seeds.json --csv results/real_reads_aligned_seeds.csv || echo "FAILED"
echo "== done"
