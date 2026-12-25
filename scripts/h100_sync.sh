#!/usr/bin/env bash
# Keep the two halves of the split work in step (scripts/h100_work.sbatch):
#   1. copy the networks finished on the H100 to the L40, so that the L40
#      streams skip them and all results end up in one place (the L40 disk);
#   2. fetch the L40's result files, so that the H100 job skips what the L40
#      has finished.
#
# A network is sent once its per-read evaluation exists, as one unit: result
# file, checkpoint and evaluation. The L40 is asked first which units it has
# not started (no training log, no result file); only those are sent. A network
# that both nodes trained therefore stays entirely the L40's, and its
# evaluation never comes from a different training than its checkpoint.
#   scripts/h100_sync.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
handled=logs/h100_synced.txt
touch "$handled"
l40() { srun --quiet -p L40-4h --cpus-per-task=2 --mem=4G --time=00:10:00 --chdir=/path/to bash -c "cd /path/to/quantized-moe-xai && $1"; }
unit_files() {   # unit_files <name with tag>: result file, checkpoint, evaluation
    local eval
    case "$1" in *_h128x64) eval="results/eval_h128x64/${1%_h128x64}.npz" ;; *) eval="results/eval_size/$1.npz" ;; esac
    echo "results/runs/gtype-family-species_$1.json" "checkpoints/gtype-family-species_$1.pt" "$eval"
}

names=()
shopt -s nullglob
for ckpt in checkpoints/gtype-family-species_b*_f*_s*_h*.pt; do
    name="$(basename "$ckpt" .pt)"; name="${name#gtype-family-species_}"
    grep -qxF "$name" "$handled" && continue
    # Complete = all three files exist and none was written in the last minute (still being saved).
    complete=1; for f in $(unit_files "$name"); do [ -n "$(find "$f" -mmin +1 2>/dev/null)" ] || complete=0; done
    [ "$complete" = 1 ] && names+=("$name")
done

if [ "${#names[@]}" -gt 0 ]; then
    wanted=$(printf '%s\n' "${names[@]}" | l40 'while read -r n; do
        case "$n" in *_h128x64) log="logs/model_h128x64/train_$n.log" ;; *) log="logs/size/train_$n.log" ;; esac
        [ -f "$log" ] || [ -f "results/runs/gtype-family-species_$n.json" ] || echo "$n"; done')
    files=()
    for n in $wanted; do files+=($(unit_files "$n")); done
    if [ "${#files[@]}" -gt 0 ]; then
        tar -cf - "${files[@]}" | l40 'tar --skip-old-files -xf -'
    fi
    printf '%s\n' "${names[@]}" >> "$handled"
    echo "$(date +%H:%M) finished here: ${names[*]}"
    echo "$(date +%H:%M) sent to the L40: ${wanted:-none (the L40 had started them)}" | tr '\n' ' '; echo
fi
l40 'tar -cf - results/runs' | tar -xf -
