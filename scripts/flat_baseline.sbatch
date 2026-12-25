#!/bin/bash
#SBATCH --job-name=qx-flat
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --chdir=/path/to/quantized-moe-xai
#SBATCH --output=/path/to/quantized-moe-xai/logs/%x_%j.out
# Flat classifiers over the 234 species, of a size matched to a tree: one
# network, trained and evaluated exactly as the trees (same folds, steps,
# batches and quantization). Two matches per tree:
#   storage   as many weights as the 30 networks of the tree together
#   compute   as many multiplications per read as the three networks that
#             hard gating evaluates
#     64 x 32 tree:   2.04 M weights -> 1744 x 128;   0.20 M per read -> 172 x 64
#     128 x 64 tree:  4.19 M weights -> 3600 x 128;   0.42 M per read -> 352 x 96
# ARCHS: space-separated hidden sizes, e.g. "1744x128 172x64". Skips what exists.
export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
export PATH=/path/to/envs/qx/bin:$PATH
cd /path/to/quantized-moe-xai
mkdir -p results/flat checkpoints/flat logs/flat
for fold in 0 1 2 3 4; do
  for arch in $ARCHS; do
    for bits in ${BITS:-32 4 1}; do
        name="species_b${bits}_f${fold}_s0_flat${arch}"
        [ -f "results/flat/${name}.json" ] || python src/train_tree.py --levels species --bits "$bits" --fold "$fold" --seed 0 \
            --steps 9000 --eval_every 1000 --stacked --hidden ${arch/x/ } --tag "_flat${arch}" \
            --out_dir results/flat --checkpoint_dir checkpoints/flat > "logs/flat/${name}.log" 2>&1 || echo "FAILED ${name}"
        echo "${name} done at $(date +%H:%M)"
    done
  done
done
echo "FLAT_DONE at $(date +%H:%M)"
