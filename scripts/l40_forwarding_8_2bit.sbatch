#!/bin/bash
#SBATCH --job-name=qx-fwd82
#SBATCH --partition=L40-4h
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --chdir=/path/to/quantized-moe-xai
#SBATCH --output=/path/to/quantized-moe-xai/logs/%x_%j.out
# Forwarding with a threshold from the validation margins for the 8-bit and 2-bit main models (Table 3 of the paper):
# their validation folds are evaluated as scripts/l40_followup.sbatch did for 32, 4 and 1 bit. No training.
export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
export PATH=/path/to/envs/qx/bin:/path/to/envs/bio/bin:$PATH
cd /path/to/quantized-moe-xai
mkdir -p logs/followup results/eval_h64x32_val
P=checkpoints/gtype-family-species
for bits in 8 2; do for fold in 0 1 2 3 4; do
  [ -f results/eval_h64x32_val/b${bits}_f${fold}_s0.npz ] || python src/evaluate_tree.py \
      --checkpoint ${P}_b${bits}_f${fold}_s0_h64x32.pt --split val \
      --out results/eval_h64x32_val/b${bits}_f${fold}_s0.npz > logs/followup/val_b${bits}_f${fold}.log 2>&1 || echo "FAILED val $bits $fold"
done; done
python - <<'PY'
import sys; sys.path.insert(0, "src")
import forwarding_curve as fc
rows = []
for bits in (8, 2):
    for fold in range(5):
        rows += fc.main_model(bits, fold, "h64x32")
fc.write("results/forwarding/specimens_8_2bit.csv", rows)
class A: specimens = "results/forwarding/specimens_8_2bit.csv"; out = "results/forwarding/curve_8_2bit.csv"
fc.curve(A)
PY
echo "ALL DONE at $(date +%H:%M)"
