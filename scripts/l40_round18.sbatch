#!/bin/bash
#SBATCH -p L40-4h
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --chdir=/path/to/quantized-moe-xai
#SBATCH --output=/path/to/quantized-moe-xai/logs/round18_%j.log
# Round 18 of the review: the on-chip tree on the public sequencing runs, the vote margins of the runs,
# the composition of fold 0 on every fold with all reads, and the integer-only form of the 2-bit linear tree.
export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
export PATH=/path/to/envs/qx/bin:/path/to/envs/bio/bin:$PATH
C=checkpoints/gtype-family-species
echo "== fixed composition, all reads"
python src/forwarding_curve.py margins --skip_main --composition "64x32@2,linear@4,linear@2" --every 1 \
    --out results/forwarding/specimens_fixed_all_reads.csv || echo "FAILED fixed composition"
echo "== public runs, alignment definition"
python src/real_reads_aligned.py --checkpoints ${C}_b2_f0_s0_c96.pt ${C}_b4_f0_s0_h64x32.pt --device cuda \
    --out results/real_reads_aligned_c96.json --csv results/real_reads_aligned_c96.csv || echo "FAILED aligned"
echo "== public runs, votes"
python src/recount_real_runs.py --checkpoints ${C}_b2_f0_s0_c96.pt ${C}_b4_f0_s0_h64x32.pt --device cuda \
    --votes_out results/real_reads_votes_c96.csv --out results/real_reads_by_library_c96.csv || echo "FAILED votes"
echo "== integer-only form"
python src/integer_reference.py --checkpoint ${C}_b2_f0_s0_hlinear.pt --out results/integer/b2_f0_s0_hlinear.json || echo "FAILED integer linear"
python src/real_runs_forwarding.py --out results/real_runs_forwarding.csv || echo "FAILED forwarding on the runs"
echo "== done"
