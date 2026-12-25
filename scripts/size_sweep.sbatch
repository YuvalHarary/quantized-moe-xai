#!/bin/bash
#SBATCH --job-name=qx-sizes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --chdir=/path/to/quantized-moe-xai
#SBATCH --output=/path/to/quantized-moe-xai/logs/%x_%j.out
# scripts/l40_size_sweep.sh as a batch job: SIZES, BITS, FOLDS and SEEDS from the environment.
export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
bash scripts/l40_size_sweep.sh
