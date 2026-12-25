#!/bin/bash
#SBATCH --job-name=qx-followup
#SBATCH --partition=L40-12h
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --chdir=/path/to/quantized-moe-xai
#SBATCH --output=/path/to/quantized-moe-xai/logs/%x_%j.out
# Follow-up runs for the open items of the readability review (2026-12-19).
#  (1) Seeds 3 to 6 of the main model (64 x 32) at 32 and 4 bit on folds 0 and 1, each attributed with 512
#      permutations like the first three, for an interval over models of the 4-bit agreement.
#  (2) Per-read records of the validation fold (the fold after the test fold) for the main model at 32, 4 and 1 bit
#      on every fold, from which thresholds are fixed that the test fold then uses (forwarding, margin-adaptive gating).
#  (3) Single networks of 4 bit with 5 and 10 times the training steps (45,000 and 90,000) on folds 0 and 1, and
#      their specimen accuracy against the number of reads per specimen; the 9,000-step networks and the tree
#      are evaluated the same way.
# Skips what exists.
export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
export PATH=/path/to/envs/qx/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/quantized-moe-xai
P=checkpoints/gtype-family-species
A=results/attribution_h64x32
mkdir -p logs/followup results/eval_h64x32_val results/flat_long checkpoints/flat

seed_stream() {   # fold bits
  fold=$1; bits=$2
  for seed in 3 4 5 6; do
    name=b${bits}_f${fold}_s${seed}_h64x32
    [ -f ${P}_${name}.pt ] || python src/train_tree.py --bits $bits --fold $fold --seed $seed --steps 9000 \
        --eval_every 1000 --stacked --hidden 64 32 --tag _h64x32 > logs/followup/train_${name}.log 2>&1 || echo "FAILED train $name"
    [ -f $A/b${bits}_f${fold}_s${seed}_p0.npz ] || python src/explain.py --checkpoint ${P}_${name}.pt --reads_per_leaf 8 \
        --permutations 512 --perm_seed 0 --out $A/b${bits}_f${fold}_s${seed}_p0.npz > logs/followup/explain_${name}.log 2>&1 || echo "FAILED explain $name"
  done
  echo "seeds fold $fold $bits bit done at $(date +%H:%M)"
}

validation_records() {
  for bits in 32 4 1; do for fold in 0 1 2 3 4; do
    [ -f results/eval_h64x32_val/b${bits}_f${fold}_s0.npz ] || python src/evaluate_tree.py \
        --checkpoint ${P}_b${bits}_f${fold}_s0_h64x32.pt --split val \
        --out results/eval_h64x32_val/b${bits}_f${fold}_s0.npz > logs/followup/val_b${bits}_f${fold}.log 2>&1 || echo "FAILED val $bits $fold"
  done; done
  echo "validation records done at $(date +%H:%M)"
}

long_flat() {     # fold arch
  fold=$1; arch=$2
  for mult in 5 10; do
    steps=$((9000 * mult))
    name="species_b4_f${fold}_s0_flat${arch}_x${mult}"
    [ -f results/flat_long/${name}.json ] || python src/train_tree.py --levels species --bits 4 --fold $fold --seed 0 \
        --steps $steps --eval_every 5000 --stacked --hidden ${arch/x/ } --tag "_flat${arch}_x${mult}" \
        --out_dir results/flat_long --checkpoint_dir checkpoints/flat > logs/followup/${name}.log 2>&1 || echo "FAILED ${name}"
    echo "${name} done at $(date +%H:%M)"
  done
}

# Four streams: the L40 has 46 GB, and a process takes 5 to 10 GB.
(seed_stream 0 32; seed_stream 0 4; validation_records) &
(seed_stream 1 32; seed_stream 1 4) &
(for arch in 1744x128 1024x128 512x128; do long_flat 0 $arch; done) &
(for arch in 1744x128 1024x128 512x128; do long_flat 1 $arch; done) &
wait

# Votes of the single networks against reads per specimen: 1x (existing), 5x and 10x steps.
ckpts=""
for fold in 0 1; do for arch in 1744x128 1024x128 512x128; do
  ckpts="$ckpts checkpoints/flat/species_b4_f${fold}_s0_flat${arch}.pt"
  for mult in 5 10; do ckpts="$ckpts checkpoints/flat/species_b4_f${fold}_s0_flat${arch}_x${mult}.pt"; done
done; done
python src/flat_vote.py $ckpts --out results/flat_long/vote.csv > logs/followup/flat_vote.log 2>&1 || echo "FAILED flat_vote"
echo "FOLLOWUP_DONE at $(date +%H:%M)"
