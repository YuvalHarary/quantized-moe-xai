#!/bin/bash
#SBATCH --job-name=qx-budget96
#SBATCH --partition=L40-4h
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --chdir=/path/to/quantized-moe-xai
#SBATCH --output=/path/to/quantized-moe-xai/logs/%x_%j.out
# The number of permutations for the best tree within 96 kB (2026-12-25), no training.
#
# The stability table and the table of cheaper attributions of the supplement (the wide tree and the 179 kB mixed tree)
# are repeated for the 96 kB tree, with the scripts that produced them, and the cheaper attributions are extended to 128
# permutations:
#
# 1. Trees. Fold 0: the three trees of scripts/l40_reference_tree96.sbatch (seeds 0 to 2; root 64x32 at 2 bits, linear
#    family networks at 4 bits, linear species networks at 2 bits). Folds 1 to 4: the tree that src/compose_budgets.py
#    selects within 96 kB on that fold (first seed), composed with src/compose_checkpoint.py and explained with 512
#    permutations as the reference (results/attribution_c96/).
# 2. For every tree: src/robustness_simulator.py on 468 simulated read pairs of its fold (results/robustness_sim_c96/),
#    src/robustness.py (results/robustness_c96/), src/cheap_explain.py (results/cheap_c96/) and
#    src/permutation_budget.py (2, 8, 32, 128 and 512 permutations against the reference and between two independent
#    estimates; results/budget_c96/).
# 3. src/permutation_budget.py for the trees of the existing tables, as a check of the script and for the comparison at
#    128 permutations: the main model at 32, 4 and 2 bits, the wide tree at 4 bits, the 179 kB tree and the 32-bit
#    counterpart of the 96 kB tree (fold 0, first seed).
# 4. Agreement between training runs at 8, 32 and 128 permutations: the three 96 kB trees of fold 0 and their three
#    32-bit counterparts explain the 1,872 reads, every model with its own permutation seed (as in
#    scripts/node_budget_equivalence.sbatch), then src/agreement_models.py (difference from the retraining baseline and
#    from the baseline matched in precision), with the 512-permutation records for comparison.
#
# Every step skips what exists, so the script can be started again.
export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
export PATH=/path/to/envs/qx/bin:/path/to/envs/bio/bin:$PATH
cd /path/to/quantized-moe-xai
C=checkpoints/gtype-family-species
L=logs/budget96
B=results/budget_c96
mkdir -p $L $B/per_read results/attribution_c96 results/robustness_sim_c96 results/robustness_c96 results/cheap_c96 \
    results/attribution_c96_budget results/error_pairs

# ---- 1. the tree within 96 kB of every fold ----------------------------------------------------------------------
python - > $L/selection.txt <<'EOF'
import csv, sys
sys.path.insert(0, "src")
from compose_budgets import best
for fold in range(5):
    with open(f"results/compose/f{fold}.csv", newline="") as handle:
        row = best(list(csv.DictReader(handle)), 96.0)
    print(fold, *[row[level].replace("@", " ") for level in ("root", "family", "species")], row["storage_kb"])
EOF
echo "selection within 96 kB (fold, root, family, species: hidden units and bits; kB):"; cat $L/selection.txt
[ "$(head -1 $L/selection.txt | cut -d' ' -f1-7)" = "0 64x32 2 linear 4 linear 2" ] || { echo "FAILED: the selection of fold 0 is not the tree of l40_reference_tree96.sbatch"; exit 1; }

: > $L/trees.txt                                     # name fold seed
for s in 0 1 2; do echo "b2_f0_s$s 0 $s" >> $L/trees.txt; done
while read fold rh rb fh fb sh sb kb; do
    [ "$fold" = 0 ] && continue
    name=b${rb}_f${fold}_s0
    [ -f ${C}_${name}_c96.pt ] || python src/compose_checkpoint.py --root ${C}_b${rb}_f${fold}_s0_h${rh}.pt \
        --family ${C}_b${fb}_f${fold}_s0_h${fh}.pt --species ${C}_b${sb}_f${fold}_s0_h${sh}.pt --tag _c96 || { echo "FAILED compose fold $fold"; continue; }
    echo "$name $fold 0" >> $L/trees.txt
done < $L/selection.txt
cat $L/trees.txt

# The read pairs of folds 1 to 4 (ART, no GPU) while the GPU works on fold 0.
(
  for fold in 1 2 3 4; do
      P=results/error_pairs/fold$fold.tsv
      [ -f $P ] || { python src/simulate_error_pairs.py --fold $fold --shifts 0 -7 -19 --out $P.tmp > $L/pairs_f$fold.log 2>&1 \
          && mv $P.tmp $P || echo "FAILED pairs fold $fold"; }
  done
  echo "PAIRS_DONE at $(date +%H:%M)"
) &
pairs_job=$!

# ---- 2. the measurements of the two tables, and the number of permutations ----------------------------------------
tree() {   # name fold seed
    local name=$1 fold=$2 seed=$3
    local ckpt=${C}_${name}_c96.pt ref=results/attribution_c96/${name}_p0.npz
    [ -f $ref ] || python src/explain.py --checkpoint $ckpt --reads_per_leaf 8 --permutations 512 --perm_seed 0 --out $ref \
        > $L/explain_$name.log 2>&1 || { echo "FAILED explain $name"; return; }
    [ -f results/robustness_sim_c96/$name.json ] || python src/robustness_simulator.py --checkpoint $ckpt \
        --pairs results/error_pairs/fold$fold.tsv --out results/robustness_sim_c96/$name.json > $L/robustness_sim_$name.log 2>&1 || echo "FAILED robustness_sim $name"
    [ -f results/robustness_c96/$name.json ] || python src/robustness.py --checkpoint $ckpt --reference $ref \
        --out results/robustness_c96/$name.json > $L/robustness_$name.log 2>&1 || echo "FAILED robustness $name"
    [ -f results/cheap_c96/$name.json ] || python src/cheap_explain.py --checkpoint $ckpt --reference $ref \
        --out results/cheap_c96/$name.json > $L/cheap_$name.log 2>&1 || echo "FAILED cheap $name"
    [ -f $B/$name.csv ] || python src/permutation_budget.py --checkpoint $ckpt --reference $ref --label "96 kB tree, fold $fold, seed $seed" \
        --out $B/$name.csv --per_read $B/per_read/$name.csv > $L/budget_$name.log 2>&1 || echo "FAILED budget $name"
    echo "tree $name done at $(date +%H:%M)"
}
export -f tree; export C L B
awk '$2 == 0' $L/trees.txt | xargs -P 3 -L 1 bash -c 'tree $0 $1 $2'
echo "FOLD0_DONE at $(date +%H:%M)"

# ---- 3. the same script on the trees of the existing tables --------------------------------------------------------
compare() {   # label-in-file checkpoint reference label
    [ -f $B/compare_$1.csv ] || python src/permutation_budget.py --checkpoint $2 --reference $3 --label "$4" \
        --out $B/compare_$1.csv > $L/budget_compare_$1.log 2>&1 || echo "FAILED compare $1"
    echo "compare $1 done at $(date +%H:%M)"
}
export -f compare
{
  for b in 32 4 2; do echo "main_b$b ${C}_b${b}_f0_s0_h64x32.pt results/attribution_h64x32/b${b}_f0_s0_p0.npz main-model-${b}-bit"; done
  echo "wide_b4 ${C}_b4_f0_s0.pt results/attribution/b4_f0_s0_p0.npz wide-tree-4-bit"
  echo "c192_b4 ${C}_b4_f0_s0_c192.pt results/attribution_c192/b4_f0_s0_p0.npz 179-kB-tree"
  echo "c96_b32 ${C}_b32_f0_s0_c96.pt results/attribution_c96/b32_f0_s0_p0.npz 32-bit-counterpart-of-the-96-kB-tree"
} | xargs -P 3 -L 1 bash -c 'compare $0 $1 $2 $3'
echo "COMPARE_DONE at $(date +%H:%M)"

# ---- 2 again, folds 1 to 4 -----------------------------------------------------------------------------------------
wait $pairs_job
awk '$2 != 0' $L/trees.txt | xargs -P 3 -L 1 bash -c 'tree $0 $1 $2'
echo "FOLDS_DONE at $(date +%H:%M)"

# ---- 4. agreement between training runs at 8, 32 and 128 permutations ----------------------------------------------
O=results/attribution_c96_budget
job() {   # bits seed budget
    local bits=$1 seed=$2 budget=$3
    local out=$O/b${bits}_f0_s${seed}_P${budget}.npz
    [ -f "$out" ] && return 0
    local pseed=$((1000 * budget + 10 * seed + (bits == 2 ? 1 : 0) + 1))
    python src/explain.py --checkpoint ${C}_b${bits}_f0_s${seed}_c96.pt --reads_per_leaf 8 --read_seed 0 \
        --permutations $budget --perm_seed $pseed --out $out > $L/explain_b${bits}_s${seed}_P${budget}.log 2>&1 \
        || echo "FAILED explain $bits s$seed P$budget"
}
export -f job; export O
for budget in 8 32 128; do for seed in 0 1 2; do for bits in 32 2; do echo "$bits $seed $budget"; done; done; done \
    | xargs -P 3 -L 1 bash -c 'job $0 $1 $2'

A=$B/agreement_models_c96.csv
rm -f $A
for extra in "" "--matched"; do
    python src/agreement_models.py results/attribution_c96/b{32,2}_f0_s[0-2]_p0.npz --arm_a 32 --arm_b 2 $extra \
        --label "96 kB tree, fold 0, 512 permutations${extra:+, matched baseline}" --out $A > $L/agree_P512${extra:+_matched}.log 2>&1 || echo "FAILED agreement 512 $extra"
    for budget in 128 32 8; do
        python src/agreement_models.py $O/b{32,2}_f0_s[0-2]_P${budget}.npz --any_perm_seed --arm_a 32 --arm_b 2 $extra \
            --label "96 kB tree, fold 0, ${budget} permutations${extra:+, matched baseline}" --out $A > $L/agree_P${budget}${extra:+_matched}.log 2>&1 || echo "FAILED agreement $budget $extra"
    done
done
cat $A
echo "ALL DONE at $(date +%H:%M)"
