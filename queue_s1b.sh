#!/bin/bash
# S1 T + FF (re-queued: the first S1 queue skipped them because its line values were too small - see failure log F-01)
cd "$(dirname "$0")/code"; export PYTHONUTF8=1
python scripts_f014o/linecheck.py s1t 20 6 150 0.8 && python scripts_f014o/runnerf.py s1t --workers 6 --cap 150 --exp-budget-h 0.8
python scripts_f014o/linecheck.py s1ff 30 6 150 0.7 && python scripts_f014o/runnerf.py s1ff --workers 6 --cap 150 --exp-budget-h 0.7
echo QUEUE_S1B_DONE
