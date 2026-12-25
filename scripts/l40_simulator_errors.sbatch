#!/bin/bash
#SBATCH --job-name=qx-simerr
#SBATCH --partition=L40-4h
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:50:00
#SBATCH --chdir=/path/to/quantized-moe-xai
#SBATCH --output=/path/to/quantized-moe-xai/logs/%x_%j.out
# Stability under the errors of the read simulator (2026-12-24), for the trees of the stability tables: the main
# model and the wide tree at five precisions (fold 0, seed 0) and the 179 kB mixed tree.
#
# 1. src/simulate_error_pairs.py: 468 test reads of fold 0 (two per species), each without errors and with the errors
#    of ART's HiSeq 2500 profile at quality shifts 0, -7 and -19 (substitution rates of about 0.2%, 1% and 5%).
# 2. src/robustness_simulator.py: decisions and explanations of both versions of every read.
#
# Every step skips what exists, so the script can be started again.
export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
export PATH=/path/to/envs/qx/bin:/path/to/envs/bio/bin:$PATH
cd /path/to/quantized-moe-xai
P=results/error_pairs/fold0.tsv
[ -f "$P" ] || python src/simulate_error_pairs.py --fold 0 --shifts 0 -7 -19 --out "$P"
for TAG in _h64x32 "" ; do
    for b in 32 8 4 2 1; do
        ckpt="checkpoints/gtype-family-species_b${b}_f0_s0${TAG}.pt"
        out="results/robustness_sim${TAG}/b${b}.json"
        [ -f "$ckpt" ] || { echo "skip $ckpt"; continue; }
        [ -f "$out" ] || python src/robustness_simulator.py --checkpoint "$ckpt" --pairs "$P" --out "$out" > /dev/null
        echo "simulator errors${TAG}: b$b done at $(date +%H:%M)"
    done
done
ckpt=checkpoints/gtype-family-species_b4_f0_s0_c192.pt
out=results/robustness_sim_c192/b4_f0_s0.json
[ -f "$out" ] || python src/robustness_simulator.py --checkpoint "$ckpt" --pairs "$P" --out "$out" > /dev/null
echo "ALL DONE at $(date +%H:%M)"
