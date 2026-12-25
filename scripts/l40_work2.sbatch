#!/bin/bash
#SBATCH --job-name=qx-work2
#SBATCH --partition=L40-12h
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --chdir=/path/to/quantized-moe-xai
#SBATCH --output=/path/to/quantized-moe-xai/logs/%x_%j.out
# Follow-up to l40_work.sbatch; starts when that job releases the GPU.
# The job lives until every stream has finished; each stream skips what
# already exists, so the job can simply be resubmitted after any interruption.
# (Work must not be attached to another job as an extra step: when that job's
# own script ends, Slurm cancels every step attached to it.)
cd /path/to/quantized-moe-xai
# Second batch. (1) The full pipeline for the 128 x 64 tree (2.1 MB at 4 bit).
# (2) The small networks that the composed trees are built from (src/compose_tree.py:
# root, family and species networks taken from different trained trees), on the
# other four folds and with two more seeds on fold 0.
(
  HIDDEN="128 64" TAG=_h128x64 bash scripts/l40_model_pipeline.sh
) > logs/stream_pipeline_h128x64.log 2>&1 &
(
  SIZES="linear 32x32" BITS="8 4 2 1" FOLDS="1 2 3 4" SEEDS=0 bash scripts/l40_size_sweep.sh
  SIZES="linear 32x32" BITS="8 4 2 1" FOLDS=0 SEEDS="1 2" bash scripts/l40_size_sweep.sh
) > logs/stream_small.log 2>&1 &
wait
echo "WORK2_DONE at $(date +%H:%M)"
