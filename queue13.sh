#!/bin/bash
# R013 queue: all pre-registered experiments from the frozen code snapshot v1 (runs_r013/_frozen_v1/code), one runner at a time.
cd "$(dirname "$0")/code"
export PYTHONUTF8=1
F=../runs_r013/_frozen_v1/code
python scripts_r013/runner13.py m  --workers 8 --cap 900 --exp-budget-h 5.5 --code $F
python scripts_r013/runner13.py t  --workers 8 --cap 600 --exp-budget-h 3.5 --code $F
python scripts_r013/runner13.py r  --workers 8 --cap 900 --exp-budget-h 4.5 --code $F
python scripts_r013/runner13.py l2 --workers 8 --cap 900 --exp-budget-h 3.0 --code $F
python scripts_r013/runner13.py n  --workers 8 --cap 900 --exp-budget-h 2.0 --code $F
echo QUEUE_DONE
