#!/bin/bash
# R007 registered-run queue. Usage: queue_r007.sh EXP [EXP ...]   (resumable: finished jobs are skipped)
set -u
R="$(cd "$(dirname "$0")" && pwd)"; cd "$R/code" || exit 1
export PYTHONUTF8=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for e in "$@"; do python scripts_r007/run_jobs.py "$e" --workers ${W:-12} >> "$R/q_r007_$e.log" 2>&1; echo "$e exit $?" >> "$R/q_r007_done.log"; done
