#!/usr/bin/env bash
# Additional runs; every step skips what exists,
# so the script can be started again after an interruption.
#
#   1. Explanations of the class each tree predicts (not the true class), main
#      model, fold 0, three seeds at 32, 4 and 1 bit.
#   2. Explanations of sequenced reads of the public runs, five precisions,
#      three seeds.
#   3. Agreement tables with paired intervals: both folds of the simulated
#      reads, the predicted class, and the sequenced reads.
#   4. The explanation of a 32-bit tree applied to the 4-bit and 1-bit trees
#      (cross-network deletion in the other direction).
set -uo pipefail
export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
export PATH=/path/to/envs/qx/bin:$PATH
cd /path/to/quantized-moe-xai
P=checkpoints/gtype-family-species
A=results/attribution_h64x32
mkdir -p logs/round3 results/agreement_pairs

for seed in 0 1 2; do
    for bits in 32 4 1; do
        out=results/attribution_h64x32pred/b${bits}_f0_s${seed}_p0.npz
        [ -f "$out" ] || python src/explain.py --checkpoint ${P}_b${bits}_f0_s${seed}_h64x32.pt --target predicted \
            --reads_per_leaf 8 --permutations 512 --out "$out" > logs/round3/pred_b${bits}_s${seed}.log 2>&1
    done
done
python src/agreement_pairs.py results/attribution_h64x32pred/b*_f0_s*_p0.npz --same_call \
    --out results/agreement_pairs/predicted_f0.csv > logs/round3/pairs_predicted.log 2>&1

for seed in 0 1 2; do
    for bits in 32 8 4 2 1; do
        out=results/attribution_real/b${bits}_f0_s${seed}_p0.npz
        [ -f "$out" ] || python src/real_explain.py --checkpoint ${P}_b${bits}_f0_s${seed}_h64x32.pt \
            --out "$out" > logs/round3/real_b${bits}_s${seed}.log 2>&1
    done
done
python src/agreement_pairs.py results/attribution_real/b*_f0_s*_p0.npz \
    --out results/agreement_pairs/sequenced_f0.csv > logs/round3/pairs_sequenced.log 2>&1

for fold in 0 1; do
    python src/agreement_pairs.py $A/b*_f${fold}_s*_p0.npz \
        --out results/agreement_pairs/simulated_f${fold}.csv > logs/round3/pairs_f${fold}.log 2>&1
done

for target in b4_f0_s0 b1_f0_s0 b4_f0_s1; do
    [ -f results/cross_deletion/${target}_h64x32.json ] && continue
    others=""
    for o in b32_f0_s0 b32_f0_s1 b32_f0_s2 b8_f0_s1 b4_f0_s0 b4_f0_s1 b4_f0_s2 b2_f0_s1 b1_f0_s0 b1_f0_s1 b1_f0_s2; do
        [ "$o" = "$target" ] && others="$others own=$A/${o}_p0.npz" || others="$others $o=$A/${o}_p0.npz"
    done
    python src/cross_deletion.py --checkpoint ${P}_${target}_h64x32.pt --explanations $others \
        --out results/cross_deletion/${target}_h64x32.json > logs/round3/cross_${target}.log 2>&1
done
echo "round 3 runs finished"
