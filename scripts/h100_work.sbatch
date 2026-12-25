#!/bin/bash
#SBATCH --job-name=qx-h100
#SBATCH --partition=H100-12h
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --chdir=/path/to/quantized-moe-xai
#SBATCH --output=/path/to/quantized-moe-xai/logs/%x_%j.out
# The H100 half of job 1372 (scripts/l40_work2.sbatch). The two nodes have
# separate disks, so the work is split by taking it from the other end: the L40
# goes through its lists front to back, this job back to front. Finished files
# are copied to the L40 with scripts/h100_sync.sh, where the L40 streams then
# skip them. If both nodes train the same network, the L40 copy is kept.
#
# The H100's GPU is shared with other users' processes, and one training takes
# about 10 GB of its memory. Two at once left under 2 GB free for everyone
# (18 Dec), so this job runs one training at a time, alternating between the
# two lists.
export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
export PATH=/path/to/envs/qx/bin:$PATH
cd /path/to/quantized-moe-xai
mkdir -p logs results/eval_h128x64 logs/model_h128x64

big() {   # big <fold>: the 128 x 64 tree on one fold, training and per-read evaluation
    local TAG=_h128x64 E=results/eval_h128x64 L=logs/model_h128x64 fold="$1" bits name
    for bits in 1 2 4 8 32; do
        name="b${bits}_f${fold}_s0"
        [ -f "results/runs/gtype-family-species_${name}${TAG}.json" ] || python src/train_tree.py --bits "$bits" --fold "$fold" \
            --seed 0 --steps 9000 --eval_every 1000 --stacked --trunk 0 --hidden 128 64 --tag "$TAG" \
            > "$L/train_${name}${TAG}.log" 2>&1 || echo "FAILED train ${name}${TAG}"
        # A result file without a checkpoint was trained on the L40 and fetched from there: nothing to do here.
        [ -f "checkpoints/gtype-family-species_${name}${TAG}.pt" ] || continue
        [ -f "$E/${name}.npz" ] || python src/evaluate_tree.py --checkpoint "checkpoints/gtype-family-species_${name}${TAG}.pt" \
            --out "$E/${name}.npz" > "$L/eval_${name}.log" 2>&1 || echo "FAILED evaluate ${name}${TAG}"
    done
    echo "_h128x64: fold $fold done on the H100 at $(date +%H:%M)"
}
small() {   # small <fold> <seed>: the small building blocks, last items of the L40 list first
    SIZES="32x32 linear" BITS="1 2 4 8" FOLDS="$1" SEEDS="$2" bash scripts/l40_size_sweep.sh
}

big 4; small 0 2; big 3; small 0 1; big 2; small 4 0; big 1; small 3 0; small 2 0
echo "H100_DONE at $(date +%H:%M)"
