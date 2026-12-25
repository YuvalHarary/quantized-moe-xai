#!/bin/bash
#SBATCH --job-name=qx-edge
#SBATCH --partition=L40-12h
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=10:00:00
#SBATCH --chdir=/path/to/quantized-moe-xai
#SBATCH --output=/path/to/quantized-moe-xai/logs/%x_%j.out
# Edge-sized models: the width sweep on fold 0, alongside what is left of the
# fold-0 explainability work on the large reference tree. Both scripts skip
# whatever already exists, so the job can be resubmitted.
cd /path/to/quantized-moe-xai
EXTRA_SEEDS=0 bash scripts/l40_fold0_xai.sh &
bash scripts/l40_size_sweep.sh &
wait
echo "EDGE_JOB_DONE at $(date +%H:%M)"
