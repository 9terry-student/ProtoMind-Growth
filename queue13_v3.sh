#!/bin/bash
# R013 queue v3 (exploratory D13-11: rs, ms; frozen snapshot v3). Waits for queue v2.
cd "$(dirname "$0")/code"
export PYTHONUTF8=1
until grep -q QUEUE_V2_DONE ../runs_r013/QUEUE_v2.log 2>/dev/null; do sleep 60; done
F=../runs_r013/_frozen_v3/code
python scripts_r013/runner13.py rs --workers 4 --cap 400 --exp-budget-h 1.6 --code $F
python scripts_r013/runner13.py ms --workers 4 --cap 400 --exp-budget-h 1.2 --code $F
echo QUEUE_V3_DONE
