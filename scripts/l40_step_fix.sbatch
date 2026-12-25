#!/bin/bash
#SBATCH --job-name=qx-stepfix
#SBATCH --partition=L40-12h
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --chdir=/path/to/quantized-moe-xai
#SBATCH --output=/path/to/quantized-moe-xai/logs/%x_%j.out
# Retrain the 8-bit trees that held a network with a non-positive quantizer
# step (src/quant.py, STEP_FLOOR), and redo what was computed from them.
#
# 18 of the 34 eight-bit trees are affected (21 networks; found by scanning
# every checkpoint for a step <= 0). Training is deterministic and the bound
# changes nothing for a step that stays positive, so a retrained tree differs
# from the old one only in the affected networks; the last step of this job
# checks that, node by node.
#
# Nothing is deleted: the old checkpoints, result files, evaluations and
# attributions are moved to checkpoints/stepbug and results/stepbug first.
# Every step is skipped when its output exists, so the job can be resubmitted.
export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
export PATH=/path/to/envs/qx/bin:$PATH
cd /path/to/quantized-moe-xai
P=gtype-family-species
OLD=results/stepbug
mkdir -p logs/stepfix checkpoints/stepbug checkpoints/stepbug/scaling $OLD/runs $OLD/scaling $OLD/compose $OLD/replacement_seed

keep() {   # keep <file> <backup folder>: move a file aside once
    [ -e "$1" ] || return 0
    mkdir -p "$2"
    [ -e "$2/$(basename "$1")" ] && return 0
    mv "$1" "$2/"
}

# ---- 0. move the affected trees and everything computed from them aside ------------
# <tag> <fold> <seed>; an empty tag ("-") is the large reference tree.
AFFECTED="- 0 0
- 1 0
_h64x32 0 0
_h64x32 0 1
_h64x32 0 2
_h64x32 1 0
_h64x32 3 0
_h64x32 4 0
_h128x64 0 1
_h128x64 0 2
_h128x64 1 0
_h128x64 2 0
_h128x64 4 0
_h32x32 0 1
_h32x32 1 0
_h32x32 2 0
_h32x32 3 0"
if [ ! -f $OLD/moved ]; then
    while read -r tag fold seed; do
        [ "$tag" = - ] && tag=""
        name="b8_f${fold}_s${seed}"
        keep "checkpoints/${P}_${name}${tag}.pt" checkpoints/stepbug
        keep "results/runs/${P}_${name}${tag}.json" $OLD/runs
        keep "results/eval${tag}/${name}.npz" "$OLD/eval${tag}"
        keep "results/eval_size/${name}${tag}.npz" $OLD/eval_size
        keep "results/attribution${tag}/${name}_p0.npz" "$OLD/attribution${tag}"
    done <<< "$AFFECTED"
    # Fold 0, seed 0 products of the two trees that have them.
    for tag in "" _h64x32; do
        keep "results/robustness${tag}/b8.json" "$OLD/robustness${tag}"
        keep "results/cheap${tag}/b8.json" "$OLD/cheap${tag}"
    done
    keep results/reject/b8_f0_s0_h64x32.json $OLD/reject
    keep checkpoints/${P}_b8_f0_s0_h64x32_bgroot.pt checkpoints/stepbug
    # The 453-species tree.
    keep results/scaling/${P}_b8_f0_s0_h64x32.json $OLD/scaling
    keep checkpoints/scaling/${P}_b8_f0_s0_h64x32.pt checkpoints/stepbug/scaling
    keep results/scaling/eval/b8_f0_s0_h64x32.npz $OLD/scaling
    # Composed trees use the 8-bit networks of every fold.
    for fold in 0 1 2 3 4; do keep "results/compose/f${fold}.csv" $OLD/compose; done
    # The 64 x 32 tree's third 8-bit seed had a dead root and was replaced by a
    # fourth (seed 3). With the root repaired, seeds 0 to 2 stand as for every
    # other bit width, and the replacement is set aside (its checkpoint stays).
    keep results/eval_h64x32/b8_f0_s3.npz $OLD/replacement_seed
    keep results/attribution_h64x32/b8_f0_s3_p0.npz $OLD/replacement_seed
    date > $OLD/moved
fi

# ---- 1. retrain, evaluate and explain, with the scripts that made the originals ----
(
  HIDDEN="64 32" TAG=_h64x32 bash scripts/l40_model_pipeline.sh
  SIZES=64x32 BITS=8 FOLDS=0 SEEDS=0 bash scripts/l40_size_sweep.sh          # its copy in results/eval_size
  TAG=_h64x32 bash scripts/l40_extras.sh
  [ -f results/reject/b8_f0_s0_h64x32.json ] || python src/reject_root.py --checkpoint checkpoints/${P}_b8_f0_s0_h64x32.pt \
      --out results/reject/b8_f0_s0_h64x32.json > logs/stepfix/reject_b8_f0_s0_h64x32.log 2>&1 || echo "FAILED reject"
) > logs/stepfix/stream_h64x32.log 2>&1 &
(
  HIDDEN="128 64" TAG=_h128x64 bash scripts/l40_model_pipeline.sh
  SIZES=32x32 BITS=8 FOLDS=0 SEEDS=1 bash scripts/l40_size_sweep.sh
  SIZES=32x32 BITS=8 FOLDS="1 2 3" SEEDS=0 bash scripts/l40_size_sweep.sh
) > logs/stepfix/stream_h128x64_h32x32.log 2>&1 &
(
  # The large reference tree: folds 0 and 1 (fold 1 was never evaluated per read).
  for fold in 0 1; do
      [ -f "results/runs/${P}_b8_f${fold}_s0.json" ] || python src/train_tree.py --bits 8 --fold "$fold" --seed 0 --steps 9000 \
          --eval_every 1000 --stacked > "logs/stepfix/train_b8_f${fold}_s0.log" 2>&1 || echo "FAILED train large fold $fold"
  done
  # Evaluation and attribution of b8_f0_s0 (the script waits for a checkpoint, so only if training succeeded).
  [ -f checkpoints/${P}_b8_f0_s0.pt ] && EXTRA_SEEDS=0 bash scripts/l40_fold0_xai.sh
  python src/analyse_attribution.py results/attribution/b*_f0_s*_p0.npz --out_dir results/attribution/analysis_f0 \
      --checkpoint_for_names checkpoints/${P}_b32_f0_s0.pt > logs/stepfix/analyse_attribution_large.log 2>&1 || echo "FAILED analysis"
  python src/analyse_eval.py results/eval/b*_f0_s*.npz --out_dir results/eval/analysis_f0 \
      > logs/stepfix/analyse_eval_large.log 2>&1 || echo "FAILED analysis"
  TAG= bash scripts/l40_extras.sh
  echo "large tree done at $(date +%H:%M)"
) > logs/stepfix/stream_large.log 2>&1 &
wait
echo "retraining done at $(date +%H:%M)"

# ---- 2. what is computed from several trees ----------------------------------------
# Five-fold tables, composed trees on every fold and the 453-species tree
# (scripts/l40_work3.sbatch skips what exists), then the composed trees of fold 0.
bash scripts/l40_work3.sbatch > logs/stepfix/work3.log 2>&1
[ -f results/compose/f0.csv ] || python src/compose_tree.py --fold 0 --out results/compose/f0.csv > logs/stepfix/compose_f0.log 2>&1 \
    || echo "FAILED compose fold 0"

# ---- 3. check: a retrained tree differs from the old one only where a step was not positive
python scripts/step_fix_report.py > $OLD/report.txt 2>&1
cat $OLD/report.txt
echo "STEPFIX_DONE at $(date +%H:%M)"
