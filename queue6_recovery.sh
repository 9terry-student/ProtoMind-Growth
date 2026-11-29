#!/bin/bash
# R004 recovery queue (v6): ONLY the 13 jobs left unfinished by queue5.sh. Every command writes a NEW run directory.
# Usage: queue6_recovery.sh guard|b5     (environment: LOOM0_RUNS, PYTHONUTF8, BLAS threads = 1)
set -u
R004="$(cd "$(dirname "$0")" && pwd)"
cd "$R004/code" || exit 1
: "${LOOM0_RUNS:?set LOOM0_RUNS}"
case "${1:-}" in
guard)
  python scripts_r004/run_suite_r004.py R004_guard_followup pend,poly 944503 2 guard uniform uniform 20,40,80 16,32,64 1500 2 > "$R004/q_guard_recovery.log" 2>&1
  echo "guard exit $?" ;;
b5)
  for env in pend hidden mode; do for r in 944701 944702 944703; do echo "$env $r"; done; done | xargs -P 2 -n 2 sh -c 'python scripts_r004/explore.py R004_B5_candidates $0 $1 80 3000 LOOM_full,ESN_L,GRU32,Acf,Apar,Cpar,Dres,Acf_lin01,Acf_jepa$( [ "$0" = mode ] && echo ",Bcf,Bres" )' > "$R004/q_b5_recovery.log" 2>&1
  echo "b5 exit $?" ;;
*) echo "usage: $0 guard|b5"; exit 2 ;;
esac
