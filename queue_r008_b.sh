#!/bin/bash
# R008 queue b: waits for queue a (e3) then runs the remaining experiments
R="$(cd "$(dirname "$0")" && pwd)"
until grep -q "^e3 exit" "$R/q_r008_done.log" 2>/dev/null; do sleep 30; done
W=14 bash "$R/queue_r008.sh" e1d e1 e6 e7 e4 e8
