#!/bin/bash
#SBATCH --job-name=qx-forward
#SBATCH --partition=L40-4h
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --chdir=/path/to/quantized-moe-xai
#SBATCH --output=/path/to/quantized-moe-xai/logs/%x_%j.out
# Vote margins of the validation and test specimens (2026-12-25), for the forwarding figure of Section 8.6: the main
# model at 32, 4 and 1 bit from its per-read records, and the best mixed tree within 96 kB on each fold. No training.
export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
export PATH=/path/to/envs/qx/bin:/path/to/envs/bio/bin:$PATH
cd /path/to/quantized-moe-xai
python src/forwarding_curve.py margins --out results/forwarding/specimens.csv
echo "ALL DONE at $(date +%H:%M)"
