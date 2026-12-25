#!/bin/bash
#SBATCH --job-name=qx-work3
#SBATCH --partition=L40-12h
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --chdir=/path/to/quantized-moe-xai
#SBATCH --output=/path/to/quantized-moe-xai/logs/%x_%j.out
# Third batch, after the five folds of every tree size are trained.
# Every step is skipped when its output exists, so the job can be resubmitted.
export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
export PATH=/path/to/envs/qx/bin:$PATH
cd /path/to/quantized-moe-xai
mkdir -p logs/work3 results/compose results/scaling/eval checkpoints/scaling

# (1) Composed trees on folds 1 to 4 (fold 0 exists): every combination of the
# root, family and species networks trained on that fold.
(
  for fold in 1 2 3 4; do
      [ -f "results/compose/f${fold}.csv" ] || python src/compose_tree.py --fold "$fold" --out "results/compose/f${fold}.csv" \
          > "logs/work3/compose_f${fold}.log" 2>&1 || echo "FAILED compose fold $fold"
      echo "compose: fold $fold done at $(date +%H:%M)"
  done
) > logs/stream_compose.log 2>&1 &

# (2) Five-fold tables for the two edge-sized trees: gating, abstention,
# per-class accuracy and ties, seed 0 of every fold.
(
  for tag in _h64x32 _h128x64; do
      python src/analyse_eval.py results/eval${tag}/b*_f*_s0.npz --out_dir "results/eval${tag}/analysis_folds" \
          > "logs/work3/analyse_eval${tag}.log" 2>&1 || echo "FAILED analysis ${tag}"
      echo "analysis${tag} done at $(date +%H:%M)"
  done
) > logs/stream_folds.log 2>&1 &

# (3) Scaling: the same trees on the 453-species set (fold 0). Results and
# checkpoints go to their own folders so that nothing that reads results/runs
# or checkpoints/ mistakes them for the 234-species trees.
(
  full="--encoded_dir data/encoded_full --genome_manifest data/manifests/genome_manifest_full.csv"
  run() {   # run <bits> <hidden sizes, x-separated>
      local name="b$1_f0_s0_h$2"
      [ -f "results/scaling/gtype-family-species_${name}.json" ] || python src/train_tree.py $full --bits "$1" --fold 0 --seed 0 \
          --steps 9000 --eval_every 1000 --stacked --trunk 0 --hidden ${2/x/ } --tag "_h$2" \
          --out_dir results/scaling --checkpoint_dir checkpoints/scaling > "logs/work3/scaling_train_${name}.log" 2>&1 \
          || { echo "FAILED scaling train ${name}"; return; }
      [ -f "results/scaling/eval/${name}.npz" ] || python src/evaluate_tree.py $full \
          --checkpoint "checkpoints/scaling/gtype-family-species_${name}.pt" --out "results/scaling/eval/${name}.npz" \
          > "logs/work3/scaling_eval_${name}.log" 2>&1 || echo "FAILED scaling evaluate ${name}"
      echo "scaling: ${name} done at $(date +%H:%M)"
  }
  for bits in 4 32 1 8 2; do run $bits 64x32; done
  for bits in 4 32 1; do run $bits 128x64; done
) > logs/stream_scaling.log 2>&1 &
wait
echo "WORK3_DONE at $(date +%H:%M)"
