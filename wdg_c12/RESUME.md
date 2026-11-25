# Frozen local run and recovery contract

Worktree: C:/pm-wdg-c12. Locked scientific commit: 04d81236aa37cec756ce1a721fd9d66d3ea1b963. Panel receipt commit: d003d44a5a8617870491d118a456af6bc824cfff. All 32 roots are complete for both roles. This is a custody and interruption recipe, with no outstanding reruns.

In the WSL working directory /mnt/c/pm-wdg-c12:

```bash
py=/home/home1/.local/state/wdg-c0-runtime/venv/bin/python
base=/home/home1/.local/state/wdg-c12
# Frozen command form. Never rerun into an existing output directory.
"$py" -B -m wdg_c12.run --family echo --output "${base}-echo-primary-v1"
# If a technical interruption actually exists, keep the original path and select only unfinished roots.
"$py" -B -m wdg_c12.run --family echo --output "${base}-echo-primary-repair" --recover-from "${base}-echo-primary-v1"
# Preserve a completed scientific panel. The analyzer deliberately refuses to replace an existing evidence backup.
"$py" -B -m wdg_c12.analyze echo
"$py" -B -m wdg_c12.analyze accumulating
"$py" -B -m wdg_c12.analyze null
"$py" -B -m wdg_c12.analyze summary
```

Original result directories follow ${base}-<family>-<primary|replay>-v1. Saved checkpoint fields, accompanying science seals, all running state evidence, pre-outcome fitted weights and restoration receipts are included in panel evidence. Re-run only a demonstrably incomplete or failed root if a different recovery is required. Preserve the failing original and the changed code scope first.
