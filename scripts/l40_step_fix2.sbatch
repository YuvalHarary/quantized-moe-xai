#!/bin/bash
#SBATCH --job-name=qx-stepfix2
#SBATCH --partition=L40-12h
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --chdir=/path/to/quantized-moe-xai
#SBATCH --output=/path/to/quantized-moe-xai/logs/%x_%j.out
# Second part of the repair of scripts/l40_step_fix.sbatch.
#
# A network is saved at its best validation step, so a quantizer step that
# turned non-positive after that step leaves no trace in the checkpoint. A
# training of every 8-bit tree that was not retrained, with the bound and a
# record of the step at every update (tests/diagnose_step.py --once), found
# three more trees in which a step reaches the bound. They are retrained here,
# so that every 8-bit tree is trained by the same procedure, and what is
# computed from them is redone. Then every 4-bit and 2-bit tree trained on
# this GPU is checked in the same way.
#
# Nothing is deleted; the old files go to checkpoints/stepbug and results/stepbug.
export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
export PATH=/path/to/envs/qx/bin:$PATH
cd /path/to/quantized-moe-xai
P=gtype-family-species
OLD=results/stepbug
mkdir -p logs/stepfix2

keep() {   # keep <file> <backup folder>: move a file aside once
    [ -e "$1" ] || return 0
    mkdir -p "$2"
    [ -e "$2/$(basename "$1")" ] && return 0
    mv "$1" "$2/"
}

# ---- 0. move the three trees and what is computed from them aside ------------------
if [ ! -f $OLD/moved2 ]; then
    while read -r tag fold seed; do
        name="b8_f${fold}_s${seed}"
        keep "checkpoints/${P}_${name}${tag}.pt" checkpoints/stepbug
        keep "results/runs/${P}_${name}${tag}.json" $OLD/runs
        keep "results/eval${tag}/${name}.npz" "$OLD/eval${tag}"
        keep "results/eval_size/${name}${tag}.npz" $OLD/eval_size
        keep "results/attribution${tag}/${name}_p0.npz" "$OLD/attribution${tag}"
        keep "results/compose/f${fold}.csv" $OLD/compose_2
    done <<< "_h64x32 2 0
_h128x64 3 0
_h32x32 4 0"
    date > $OLD/moved2
fi

# ---- 1. retrain and evaluate, with the scripts that made the originals -------------
( HIDDEN="64 32" TAG=_h64x32 bash scripts/l40_model_pipeline.sh ) > logs/stepfix2/stream_h64x32.log 2>&1 &
( HIDDEN="128 64" TAG=_h128x64 bash scripts/l40_model_pipeline.sh ) > logs/stepfix2/stream_h128x64.log 2>&1 &
( SIZES=32x32 BITS=8 FOLDS=4 SEEDS=0 bash scripts/l40_size_sweep.sh ) > logs/stepfix2/stream_h32x32.log 2>&1 &
wait
echo "retraining done at $(date +%H:%M)"

# ---- 2. five-fold tables and composed trees ----------------------------------------
bash scripts/l40_work3.sbatch > logs/stepfix2/work3.log 2>&1
python scripts/step_fix_report.py > $OLD/report2.txt 2>&1
cat $OLD/report2.txt
echo "STEPFIX2_DONE at $(date +%H:%M)"

# ---- 3. the bound in every 4-bit and 2-bit tree trained on this GPU ----------------
check() {   # check <bits> <fold> <seed> <tag or -> <hidden...>
    local bits=$1 fold=$2 seed=$3 tag=$4; shift 4
    [ "$tag" = - ] && tag=""
    python tests/diagnose_step.py --bits "$bits" --fold "$fold" --seed "$seed" --tag "$tag" --hidden "$@" --once \
        || echo "FAILED check $bits $fold $seed $tag"
}
for bits in 4 2; do
  (
    for fs in "0 1" "0 2" "1 0" "2 0" "3 0" "4 0"; do
        check $bits $fs _h64x32 64 32
        check $bits $fs _h128x64 128 64
        check $bits $fs _h32x32 32 32
        check $bits $fs _hlinear 0
    done
    check $bits 1 0 - 1024 128
    check $bits 0 0 _h256x64 256 64
    check $bits 0 0 _h512x128 512 128
    # The 453-species trees.
    for size in "64 32" "128 64"; do
        python tests/diagnose_step.py --bits $bits --fold 0 --seed 0 --tag "_h${size/ /x}" --hidden $size --once \
            --encoded_dir data/encoded_full --genome_manifest data/manifests/genome_manifest_full.csv --runs_dir results/scaling \
            | sed 's/^/453 species: /'
    done
  ) > logs/stepfix2/check_b${bits}.log 2>&1 &
done
wait
cat logs/stepfix2/check_b4.log logs/stepfix2/check_b2.log
echo "STEPCHECK_DONE at $(date +%H:%M)"
