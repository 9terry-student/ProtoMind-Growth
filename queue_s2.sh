#!/bin/bash
# S2 queue: waits for the S1 queue, then line check + runner.
cd "$(dirname "$0")"
while ! grep -q QUEUE_S1_DONE runs_f014o/QUEUE_S1.log 2>/dev/null; do sleep 30; done
cd code; export PYTHONUTF8=1
python scripts_f014o/linecheck.py s2 105 10 400 4.0 && python scripts_f014o/runnerf.py s2 --workers 10 --cap 400 --exp-budget-h 4.0
echo QUEUE_S2_DONE
