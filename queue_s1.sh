#!/bin/bash
# S1 queue (F014 Track O). Each experiment: line check, then runner with --exp-budget-h = line.
cd "$(dirname "$0")/code"
export PYTHONUTF8=1
run() { python scripts_f014o/linecheck.py $1 $2 $3 $4 $5 && python scripts_f014o/runnerf.py $1 --workers $3 --cap $4 --exp-budget-h $5; }
run s1m 55 12 300 3.0
run s1r 60 12 300 2.5
run s1n 55 6 300 1.0
run s1t 20 12 200 0.8
run s1ff 30 12 200 0.7
echo QUEUE_S1_DONE
