#!/bin/bash
#SBATCH --job-name=qx-genome
#SBATCH --partition=L40-4h
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --chdir=/path/to/quantized-moe-xai
#SBATCH --output=/path/to/quantized-moe-xai/logs/%x_%j.out
# Attribution laid back onto the genome (src/genome_map.py): six test genomes
# of fold 0, the 64 x 32 tree at every bit width, with further seeds at 32, 4
# and 1 bit for the seed-to-seed reference. Skips what exists.
export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
export PATH=/path/to/envs/qx/bin:$PATH
cd /path/to/quantized-moe-xai
P=checkpoints/gtype-family-species
TAG=${TAG:-_h64x32}
python src/genome_map.py --accessions OQ297701.1 U69588.1 NC_035889.1 PV051166.1 MT583339.1 PZ894901.1 \
    --checkpoints ${P}_b32_f0_s0${TAG}.pt ${P}_b32_f0_s1${TAG}.pt ${P}_b8_f0_s0${TAG}.pt ${P}_b4_f0_s0${TAG}.pt ${P}_b4_f0_s1${TAG}.pt \
                  ${P}_b2_f0_s0${TAG}.pt ${P}_b1_f0_s0${TAG}.pt ${P}_b1_f0_s1${TAG}.pt ${P}_b32_f0_s2${TAG}.pt \
    --out_dir results/genome_map${TAG} || echo "FAILED genome map"
python src/genome_map.py --summarize --out_dir results/genome_map${TAG} --annotation_dir data/annotation || echo "FAILED summary"
echo "GENOME_MAP_DONE at $(date +%H:%M)"
