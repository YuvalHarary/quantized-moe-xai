#!/bin/bash
#SBATCH --job-name=qx-ref96
#SBATCH --partition=L40-4h
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:50:00
#SBATCH --chdir=/path/to/quantized-moe-xai
#SBATCH --output=/path/to/quantized-moe-xai/logs/%x_%j.out
# Two computations (2026-12-24), both on the main-model records of the paper:
#
# 1. The best tree within 96 kB (Table S9, row 96, fold 0: root 64x32 at 2 bits, linear family networks at 4 bits,
#    linear species networks at 2 bits; 89 kB) and its 32-bit counterpart (the same sizes at 32 bits), composed from
#    the networks of seeds 0 to 2 (src/compose_checkpoint.py, tag _c96) like the 179 kB tree of Section S5.
#    Per-read evaluation (src/evaluate_tree.py) and Shapley attribution of the same 1,872 reads with 512 permutations;
#    then the tables of src/analyse_eval.py and src/analyse_attribution.py.
#
# 2. A second Shapley reference: src/explain.py --reference read (every permutation starts from the values that the
#    5-mers of the read have in a random read of another species of the fold, instead of from the absent 5-mers).
#    The seven 32-bit and seven 4-bit models of folds 0 and 1 and three 1-bit models per fold explain the same 1,872
#    reads as results/attribution_h64x32/, with 128 permutations (every model its own permutation seed, as in
#    scripts/node_budget_equivalence.sbatch) and with 512 (permutation seed 0, as in results/attribution_h64x32/).
#    Then src/agreement_models.py (difference from the retraining baseline and from the baseline matched in precision).
#
# Every step skips what exists, so the script can be started again.
export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
export PATH=/path/to/envs/qx/bin:/path/to/envs/bio/bin:$PATH
cd /path/to/quantized-moe-xai
C=checkpoints/gtype-family-species
T=_c96
R=results/attribution_h64x32_ref
mkdir -p results/eval$T results/attribution$T logs/model$T $R logs/ref results/agreement_ref

# ---- 1. the 96 kB tree -------------------------------------------------------------------------------------------
for s in 0 1 2; do
  [ -f ${C}_b2_f0_s${s}${T}.pt ] || python src/compose_checkpoint.py --root ${C}_b2_f0_s${s}_h64x32.pt \
      --family ${C}_b4_f0_s${s}_hlinear.pt --species ${C}_b2_f0_s${s}_hlinear.pt --tag $T || echo "FAILED compose b2 s$s"
  [ -f ${C}_b32_f0_s${s}${T}.pt ] || python src/compose_checkpoint.py --root ${C}_b32_f0_s${s}_h64x32.pt \
      --family ${C}_b32_f0_s${s}_hlinear.pt --species ${C}_b32_f0_s${s}_hlinear.pt --tag $T || echo "FAILED compose b32 s$s"
done

tree96() {   # bits seed
    local name=b$1_f0_s$2 ckpt=${C}_b$1_f0_s$2${T}.pt
    [ -f results/eval$T/$name.npz ] || python src/evaluate_tree.py --checkpoint $ckpt --out results/eval$T/$name.npz \
        > logs/model$T/eval_$name.log 2>&1 || echo "FAILED eval $name"
    [ -f results/attribution$T/${name}_p0.npz ] || python src/explain.py --checkpoint $ckpt --reads_per_leaf 8 \
        --permutations 512 --perm_seed 0 --out results/attribution$T/${name}_p0.npz \
        > logs/model$T/explain_$name.log 2>&1 || echo "FAILED explain $name"
}
export -f tree96; export C T
for s in 0 1 2; do for b in 2 32; do echo "$b $s"; done; done | xargs -P 3 -L 1 bash -c 'tree96 $0 $1'

python src/analyse_eval.py results/eval$T/b*_f0_s*.npz --out_dir results/eval$T/analysis_f0 > logs/model$T/analyse_eval.log 2>&1 || echo "FAILED analyse_eval"
python src/analyse_attribution.py results/attribution$T/b*_f0_s*_p0.npz --out_dir results/attribution$T/analysis_f0 \
    --checkpoint_for_names ${C}_b32_f0_s0${T}.pt > logs/model$T/analyse_attribution.log 2>&1 || echo "FAILED analyse_attribution"
echo "TREE96_DONE at $(date +%H:%M)"

# ---- 2. the second reference -------------------------------------------------------------------------------------
refjob() {   # fold bits seed budget
    local fold=$1 bits=$2 seed=$3 budget=$4 out pseed k=0
    [ "$bits" = 4 ] && k=1
    [ "$bits" = 1 ] && k=2
    if [ "$budget" = 512 ]; then pseed=0; out=$R/b${bits}_f${fold}_s${seed}_p0.npz
    else pseed=$((1000 * budget + 100 * fold + 10 * seed + k + 1)); out=$R/b${bits}_f${fold}_s${seed}_P${budget}.npz; fi
    [ -f "$out" ] && return 0
    python src/explain.py --checkpoint ${C}_b${bits}_f${fold}_s${seed}_h64x32.pt --reads_per_leaf 8 --read_seed 0 \
        --permutations $budget --perm_seed $pseed --reference read --out $out \
        > logs/ref/b${bits}_f${fold}_s${seed}_P${budget}.log 2>&1 || echo "FAILED ref $fold $bits $seed $budget"
}
export -f refjob; export R

for budget in 128 512; do
  for fold in 0 1; do
    for seed in 0 1 2 3 4 5 6; do for bits in 32 4; do echo "$fold $bits $seed $budget"; done; done
    for seed in 0 1 2; do echo "$fold 1 $seed $budget"; done
  done
done | xargs -P 4 -L 1 bash -c 'refjob $0 $1 $2 $3'
echo "REF_RECORDS_DONE at $(date +%H:%M)"

agree() {   # fold budget extra-args...
    local fold=$1 budget=$2; shift 2
    if [ "$budget" = 512 ]; then
        python src/agreement_models.py $R/b{32,4}_f${fold}_s*_p0.npz "$@" --label "second reference, fold ${fold}, 512 permutations" \
            --out results/agreement_ref/agreement_models_reference.csv
    else
        python src/agreement_models.py $R/b{32,4}_f${fold}_s*_P${budget}.npz --any_perm_seed "$@" \
            --label "second reference, fold ${fold}, ${budget} permutations" --out results/agreement_ref/agreement_models_reference.csv
    fi
}
for budget in 512 128; do for fold in 0 1; do
    agree $fold $budget --arm_a 32 --arm_b 4 > logs/ref/agree_f${fold}_P${budget}.log 2>&1 || echo "FAILED agree $fold $budget"
    agree $fold $budget --arm_a 32 --arm_b 4 --matched > logs/ref/agree_matched_f${fold}_P${budget}.log 2>&1 || echo "FAILED agree matched $fold $budget"
done; done
for budget in 512 128; do for fold in 0 1; do
    if [ "$budget" = 512 ]; then
        python src/agreement_models.py $R/b{32,1}_f${fold}_s[0-2]_p0.npz --arm_a 32 --arm_b 1 --label "second reference, fold ${fold}, 1 bit, 512 permutations" \
            --out results/agreement_ref/agreement_models_reference.csv > logs/ref/agree1_f${fold}_P${budget}.log 2>&1 || echo "FAILED agree1"
    else
        python src/agreement_models.py $R/b{32,1}_f${fold}_s[0-2]_P${budget}.npz --any_perm_seed --arm_a 32 --arm_b 1 \
            --label "second reference, fold ${fold}, 1 bit, ${budget} permutations" --out results/agreement_ref/agreement_models_reference.csv \
            > logs/ref/agree1_f${fold}_P${budget}.log 2>&1 || echo "FAILED agree1"
    fi
done; done
echo "REF_DONE at $(date +%H:%M)"
