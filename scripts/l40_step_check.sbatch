#!/bin/bash
#SBATCH --job-name=qx-stepcheck
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --chdir=/path/to/quantized-moe-xai
#SBATCH --output=/path/to/quantized-moe-xai/logs/%x_%j.out
# Trains each tree named in TREES twice on this GPU, without and with the
# positive bound on the quantizer step, and lists the networks that differ
# (tests/diagnose_step.py). With ONCE=1 each tree is trained once, with the
# bound, and the networks that reached it are listed: none means that a tree
# trained before the repair stands. A tree has to be checked on the GPU it was
# trained on. TREES: "<fold> <seed> <tag> <hidden...>;" entries, or with
# ONCE=1 "<bits> <fold> <seed> <tag> <hidden...>;".
export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
export PATH=/path/to/envs/qx/bin:$PATH
cd /path/to/quantized-moe-xai
echo "$TREES" | tr ';' '\n' | while read -r line; do
    [ -z "$line" ] && continue
    if [ "${ONCE:-0}" = 1 ]; then read -r bits fold seed tag hidden <<< "$line"; once=--once
    else bits=8; read -r fold seed tag hidden <<< "$line"; once=; fi
    [ "$tag" = - ] && tag=""
    python tests/diagnose_step.py --bits "$bits" --fold "$fold" --seed "$seed" --tag "$tag" --hidden $hidden $once \
        || echo "FAILED $bits $fold $seed $tag"
done
echo "STEPCHECK_DONE at $(date +%H:%M)"
