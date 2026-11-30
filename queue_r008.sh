#!/bin/bash
# R008 registered-run queue. Usage: queue_r008.sh EXP [EXP ...]   (resumable: finished jobs are skipped)
set -u
R="$(cd "$(dirname "$0")" && pwd)"; cd "$R/code" || exit 1
export PYTHONUTF8=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for e in "$@"; do python scripts_r008/run_jobs.py "$e" --workers ${W:-12} >> "$R/q_r008_$e.log" 2>&1; echo "$e exit $?" >> "$R/q_r008_done.log"; done
