#!/bin/bash
#SBATCH --job-name=qx-review-n
#SBATCH --partition=L40-4h
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --chdir=/path/to/quantized-moe-xai
#SBATCH --output=/path/to/quantized-moe-xai/logs/%x_%j.out
# Two checks of 2026-12-25, no training.
#  1. The best mixed tree within 96 kB voted over all 4,000 reads of a specimen instead of every fourth read, with its
#     forwarding curve, so that both design points are stated at the same number of reads.
#  2. Kraken2 with the hash table of its database capped at the memory of the two design points (1 MB and 96 kB),
#     on the same genomes and reads as results/kraken2_fold*.json.
export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
export PATH=/path/to/envs/qx/bin:/path/to/envs/bio/bin:$PATH
cd /path/to/quantized-moe-xai
for cap in 1000 96; do
  for fold in 0 1 2 3 4; do
    python src/kraken2_baseline.py --fold $fold --threads 32 --max_db_kb $cap > logs/kraken2_cap${cap}_f${fold}.log 2>&1 \
      && echo "kraken2 cap $cap kB fold $fold: done" || { echo "kraken2 cap $cap kB fold $fold: FAILED"; tail -5 logs/kraken2_cap${cap}_f${fold}.log; }
  done
done
python src/forwarding_curve.py margins --bits 4 --every 1 --out results/forwarding/specimens_all_reads.csv
python src/forwarding_curve.py curve --specimens results/forwarding/specimens_all_reads.csv --out results/forwarding/curve_all_reads.csv
echo "ALL DONE at $(date +%H:%M)"
