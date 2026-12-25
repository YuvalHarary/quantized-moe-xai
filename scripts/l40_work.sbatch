#!/bin/bash
#SBATCH --job-name=qx-work
#SBATCH --partition=L40-12h
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --chdir=/path/to/quantized-moe-xai
#SBATCH --output=/path/to/quantized-moe-xai/logs/%x_%j.out
# All the remaining training and analysis, as three streams sharing the GPU.
# The job lives until every stream has finished; each stream skips what
# already exists, so the job can simply be resubmitted after any interruption.
# (Work must not be attached to another job as an extra step: when that job's
# own script ends, Slurm cancels every step attached to it.)
cd /path/to/quantized-moe-xai
(
  HIDDEN="64 32" TAG=_h64x32 bash scripts/l40_model_pipeline.sh
) > logs/stream_pipeline_h64x32.log 2>&1 &
(
  bash scripts/l40_trunk_sweep.sh
  TRUNKS="128" HEADS="64" BITS="32 4 2 1" bash scripts/l40_trunk_sweep.sh
  TRUNKS="256" HEADS="64" BITS="4 2 1" bash scripts/l40_trunk_sweep.sh
  TRUNKS="512" HEADS="0 32" BITS="2 1" bash scripts/l40_trunk_sweep.sh
) > logs/stream_trunk.log 2>&1 &
(
  SIZES=linear BITS="8 2" bash scripts/l40_size_sweep.sh
  SIZES="128x64 64x32 32x32 256x64" BITS="8 2" bash scripts/l40_size_sweep.sh
) > logs/stream_sizes.log 2>&1 &
wait
echo "WORK_DONE at $(date +%H:%M)"
