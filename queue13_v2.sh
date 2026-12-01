#!/bin/bash
# R013 queue v2 (extensions FF, X; frozen snapshot v2). Waits for queue v1 to finish (one runner at a time).
cd "$(dirname "$0")/code"
export PYTHONUTF8=1
until grep -q QUEUE_DONE ../runs_r013/QUEUE_v1.log; do sleep 60; done
F=../runs_r013/_frozen_v2/code
python scripts_r013/runner13.py ff --workers 6 --cap 400 --exp-budget-h 2.0 --code $F
python scripts_r013/runner13.py x  --workers 6 --cap 350 --exp-budget-h 2.0 --code $F
echo QUEUE_V2_DONE
