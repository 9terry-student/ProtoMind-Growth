#!/bin/bash
# R005 experiment queue (runs after E1). Each run_jobs call is resumable; rerunning this script skips done jobs.
# KC_MAIN / KC_MODE in code/kcloom/core.py must be set to the P1-chosen KC v2 before e1v2/e3/e5/e6 start.
cd /c/Users/Home1/NOUS_R005/repo/code
export PYTHONUTF8=1
until grep -q "e1 finished" ../runs_r005/E1_queue.log 2>/dev/null; do sleep 60; done
until grep -q "p1 finished" ../runs_r005/P1_queue.log 2>/dev/null; do sleep 60; done
until [ -f ../runs_r005/KC_MAIN_SET.flag ]; do sleep 60; done
for E in e4 gc e1v2 e3 e5 e6; do
  python scripts_r005/run_jobs.py $E --workers 15 >> ../runs_r005/${E^^}_queue.log 2>&1
done
echo "QUEUE_DONE $(date -u +%FT%TZ)" >> ../runs_r005/QUEUE_DONE.flag
