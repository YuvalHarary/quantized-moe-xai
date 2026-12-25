#!/usr/bin/env bash
# Move files to and from the L40S node and run commands there.
#
# The L40 node does not mount /home, does not know this user account, and its
# /data is a separate disk that is not synchronised with the login node. The
# only channel is a Slurm job's standard input and output, so files travel as
# a tar stream through srun.
#
#   scripts/l40.sh push  [path ...]      copy paths (default: the code) to the L40
#   scripts/l40.sh pull  path [path ...] copy paths back from the L40
#   scripts/l40.sh run   CMD ...         run CMD on the L40, CPU only
#   scripts/l40.sh gpu   CMD ...         run CMD on the L40 with its GPU
#   scripts/l40.sh attach JOB CMD ...    run CMD as a step of running job JOB, sharing
#                                        its GPU; short work only, the step dies with the job
#
# Environment: L40_CPUS (default 16), L40_MEM (default 32G),
#              L40_TIME (default 04:00:00), L40_PART (default L40-4h).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REMOTE="/path/to/quantized-moe-xai"
CPUS="${L40_CPUS:-16}"
MEM="${L40_MEM:-32G}"
TIME="${L40_TIME:-04:00:00}"
PART="${L40_PART:-L40-4h}"

# The account has no passwd entry on the L40, so tools that look the user up
# need these set; the virtual environment and conda tools live under /path/to.
PREAMBLE='export HOME=/path/to USER=user LOGNAME=user PYTHONUNBUFFERED=1
export PATH=/path/to/envs/qx/bin:/path/to/envs/bio/bin:$PATH
mkdir -p '"$REMOTE"' && cd '"$REMOTE"

remote() {  # remote <extra srun args...> -- <shell command string>
    local extra=()
    while [ "$1" != "--" ]; do extra+=("$1"); shift; done
    shift
    srun --quiet -p "$PART" --cpus-per-task="$CPUS" --mem="$MEM" --time="$TIME" \
         --chdir=/path/to "${extra[@]}" bash -c "$PREAMBLE
$1"
}

cmd="${1:-}"; shift || true
case "$cmd" in
  push)
    cd "$ROOT"
    if [ "$#" -eq 0 ]; then set -- src data/*.py data/manifests scripts; fi
    tar -cf - "$@" | remote -- "tar -xf - && echo pushed: $*"
    ;;
  pull)
    cd "$ROOT"
    remote -- "tar -cf - $*" | tar -xf -
    echo "pulled: $*"
    ;;
  run)
    remote -- "$*"
    ;;
  gpu)
    remote --gres=gpu:1 -- "$*"
    ;;
  attach)
    job="$1"; shift
    srun --quiet --jobid="$job" --overlap --chdir=/path/to bash -c "$PREAMBLE
$*"
    ;;
  *)
    sed -n 2,15p "${BASH_SOURCE[0]}"; exit 1
    ;;
esac
