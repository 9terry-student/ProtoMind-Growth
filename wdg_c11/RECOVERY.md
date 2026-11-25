# Designated checkpoint restore failure

The two v1 attempts of root 1000331296001 completed their evaluation journals before the cross-process checkpoint assertion failed. The saved JSON field is named trace and the in-memory field is named side. The loader assigned a new unused trace attribute and did not restore side. The fix maps this existing wire field to side. The evaluator, task results, training steps, RNG schedule, protocol, comparisons and decision thresholds remain those of the preregistration. Other roots retain v1 results.

The immutable original freeze is in frozen_v1.json and the original preregistration commit. Both failed checkpoints and their SQLite files are retained by analyze. Technical recovery reruns introduce no new world roots.

Under C:/pm-wdg-c11 in the Linux/WSL runtime, use:

```bash
py=/home/home1/.local/state/wdg-c0-runtime/venv/bin/python
base=/home/home1/.local/state/wdg-c11
"$py" -B -m wdg_c11.run --family delay --output "${base}-delay-primary-restorefix" --recover-from "${base}-delay-primary-v1"
"$py" -B -m wdg_c11.run --family delay --output "${base}-delay-replay-restorefix" --recover-from "${base}-delay-replay-v1"
"$py" -B -m wdg_c11.analyze delay restorefix
"$py" -B -m wdg_c11.analyze hysteresis
"$py" -B -m wdg_c11.analyze summary
```

Output paths are exclusive. Preserve existing receipts when continuing.
