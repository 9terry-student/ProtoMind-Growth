#!/bin/bash
# R004 experiment queue v2 (replaces queue.sh before it started any job). Every command writes a NEW run directory.
cd /home/claude/r004/code
export LOOM0_RUNS=/home/claude/r004/runs_r004
while pgrep -f "R004_B1B3B5_main" > /dev/null; do sleep 20; done
python3 scripts_r004/run_suite_r004.py R004_HL4_compose pend,hidden,poly 944601 6 main blocked alternating,uniform 20,40 16,32 1500 2 > /home/claude/r004/q_hl4.log 2>&1
python3 scripts_r004/exp_laws.py R004_B4_laws conserve,nonconserve,energy,energy_nc,energy_wide,energy_wide_nc,pend 945501 6 1500 2 > /home/claude/r004/q_b4.log 2>&1
python3 scripts_r004/exp_reuse.py R004_B6_reuse 946001 6 800 2 > /home/claude/r004/q_b6.log 2>&1
python3 scripts_r004/run_suite_r004.py R004_B2x_paths pend,hidden,poly 944501 4 b2x uniform uniform 20,40,80 16,32,64 1500 2 > /home/claude/r004/q_b2x.log 2>&1
python3 scripts_r004/run_suite_r004.py R004_guard_followup pend,poly 944501 6 guard uniform uniform 20,40,80 16,32,64 1500 2 > /home/claude/r004/q_guard.log 2>&1
for env in pend hidden mode; do for r in 944701 944702 944703 944704; do echo "$env $r"; done; done | xargs -P 2 -n 2 sh -c 'python3 scripts_r004/explore.py R004_B5_candidates $0 $1 80 3000 LOOM_full,ESN_L,GRU32,Acf,Apar,Cpar,Dres,Acf_lin01,Acf_jepa$( [ "$0" = mode ] && echo ",Bcf,Bres" )' > /home/claude/r004/q_b5.log 2>&1
echo QUEUE_DONE > /home/claude/r004/queue_done.flag
