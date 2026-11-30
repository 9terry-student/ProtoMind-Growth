#!/bin/bash
# second R007 queue: starts after the first queue (e2b e3 e6) has finished
R="$(cd "$(dirname "$0")" && pwd)"
until grep -q "^e6 exit" "$R/q_r007_done.log" 2>/dev/null; do sleep 30; done
W=14 "$R/queue_r007.sh" e2a e7 gc e5 e4
