#!/bin/bash
#SBATCH --job-name=qx-converge
#SBATCH --partition=L40-12h
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --chdir=/path/to/quantized-moe-xai
#SBATCH --output=/path/to/quantized-moe-xai/logs/%x_%j.out
# Fold 0 at every bit width, and a three-times longer schedule at the two
# ends of the ladder to see whether 3000 steps per node has converged.
export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
export PATH=/path/to/envs/qx/bin:$PATH
set -e
for bits in 8 2; do python src/train_tree.py --bits $bits --fold 0 --tag _pilot | grep -v "classes  val" | tail -30; done
for bits in 32 1; do python src/train_tree.py --bits $bits --fold 0 --steps 9000 --eval_every 1000 --tag _long | grep -v "classes  val" | tail -30; done
echo ALL_DONE
