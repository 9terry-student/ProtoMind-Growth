# FKC-050 reproducibility and handoff

Read the [design](DESIGN.md), [registration](registry/CONFIRMATORY.json), [execution record](EXECUTION_STATE.md) and [findings](RESULTS.md). The dedicated branch starts at FKC-049 `287ea27` and preserves all prior phases. The v1.8.0 source remains at `325dfea`, while v1.9.0 remains pinned by `a2cd972`. The supplied revision experiment is an isolated adapter.

Python 3.13 is required for the pinned chronological monitor. Resume missing arms using the same cohort, registered code and scratch prefix:

```text
python -B -u -m fkc050.run confirmatory scratch-fkc050
```

The runner skips complete matched arm archives. One atomic P12 checkpoint per seed supports restarting an incomplete continuation. During the proactive continuation the relationship store carries only current witnessed rows. The complete archive records relationship state and outcomes for verification. It never supplies evidence or selection labels to the learner.

Reassess the frozen results with fresh output paths:

```text
python -m zipfile -e fkc050/results/confirmatory.zip scratch-fkc050-verify
python -B -u -m fkc050.verify confirmatory scratch-fkc050-verify scratch-fkc050-report.json
python -B -m fkc050.archive_audit fkc050/results/confirmatory.zip fkc050/registry/CONFIRMATORY.json fkc050/results/confirmatory_report.json scratch-fkc050-audit.json
```

Reproduce the descriptive final-pool query with `python -B -m fkc050.deletion_check fkc050/results/confirmatory.zip scratch-fkc050-deletions.json`. The mathematical assessor replays chronological construction, relation witnesses, revision scope and final state. The standalone audit uses raw evidence to recompute major readouts without importing the Core or assessor. Runtime fields naturally differ on re-execution.

Rebuild the publication mirror from the final branch:

```text
python -B -m fkc050.preserve scratch-preserve050 "G:/내 드라이브/ProtoMind-Archive"
```

The bundle requires `287ea27b2bd8e597b4029288ebebc95f1573c493`. The export verifies bytes against Git object IDs, validates the bundle and hashes the mirror. Read back the API-uploaded manifest and verify the mirrored file SHA-256 metadata. Keep all archives outside operational learning.
