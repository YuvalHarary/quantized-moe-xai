#!/bin/bash
#SBATCH --job-name=qx-rerun
#SBATCH --partition=L40-4h
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --chdir=/path/to/quantized-moe-xai
#SBATCH --output=/path/to/quantized-moe-xai/logs/%x_%j.out
# The 64 x 32 tree at 2 bit on fold 3, which stopped at the old stack check.
export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
export PATH=/path/to/envs/qx/bin:$PATH
cd /path/to/quantized-moe-xai
TAG=_h64x32; name=b2_f3_s0
python src/train_tree.py --bits 2 --fold 3 --seed 0 --steps 9000 --eval_every 1000 --stacked --trunk 0 --hidden 64 32 --tag $TAG \
    > logs/model$TAG/train_${name}${TAG}.log 2>&1 || { echo "FAILED train"; tail -n 3 logs/model$TAG/train_${name}${TAG}.log; exit 1; }
grep "stack check" logs/model$TAG/train_${name}${TAG}.log
python src/evaluate_tree.py --checkpoint checkpoints/gtype-family-species_${name}${TAG}.pt --out results/eval$TAG/${name}.npz \
    > logs/model$TAG/eval_${name}.log 2>&1 || echo "FAILED evaluate"
echo "RERUN_DONE at $(date +%H:%M)"
