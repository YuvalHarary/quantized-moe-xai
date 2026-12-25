#!/usr/bin/env bash
# Post-training quantization of the 32-bit main model (three seeds, fold 0) to
# 8, 4 and 2 bit: accuracy, and the agreement of the explanations with those of
# the 32-bit networks. Skips what exists.
#   bash scripts/ptq_study.sh
set -uo pipefail
export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
export PATH=/path/to/envs/qx/bin:$PATH
cd /path/to/quantized-moe-xai
P=checkpoints/gtype-family-species
E=results/eval_h64x32ptq; A=results/attribution_h64x32ptq
mkdir -p $E $A logs/ptq
for seed in 0 1 2; do
    cp -n results/attribution_h64x32/b32_f0_s${seed}_p0.npz $A/ 2>/dev/null
    for bits in 8 4 2; do
        name=b${bits}_f0_s${seed}
        [ -f ${P}_${name}_h64x32ptq.pt ] || python src/ptq.py --checkpoint ${P}_b32_f0_s${seed}_h64x32.pt --bits $bits --tag _h64x32ptq \
            > logs/ptq/ptq_${name}.log 2>&1 || echo "FAILED ptq $name"
        [ -f $E/${name}.npz ] || python src/evaluate_tree.py --checkpoint ${P}_${name}_h64x32ptq.pt --out $E/${name}.npz \
            > logs/ptq/eval_${name}.log 2>&1 || echo "FAILED evaluate $name"
        [ -f $A/${name}_p0.npz ] || python src/explain.py --checkpoint ${P}_${name}_h64x32ptq.pt --reads_per_leaf 8 --permutations 512 \
            --perm_seed 0 --out $A/${name}_p0.npz > logs/ptq/explain_${name}.log 2>&1 || echo "FAILED explain $name"
        echo "$name done at $(date +%H:%M)"
    done
done
python src/analyse_eval.py $E/b*_f0_s*.npz --out_dir $E/analysis_f0 > logs/ptq/analyse_eval.log 2>&1 || echo "FAILED analyse_eval"
python src/analyse_attribution.py $A/b*_f0_s*_p0.npz --out_dir $A/analysis_f0 --checkpoint_for_names ${P}_b32_f0_s0.pt \
    > logs/ptq/analyse_attribution.log 2>&1 || echo "FAILED analyse_attribution"
echo "PTQ_DONE at $(date +%H:%M)"
