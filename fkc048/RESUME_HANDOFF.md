# FKC-048 handoff

Start from the FKC-048 research branch. The [registered plan](registry/CONFIRMATORY.json) is the authority for the cohort, assessment criteria and code digests. Read the [execution state](EXECUTION_STATE.md) and [review record](REVIEW_RECORD.md) before using the results.

Python 3.13 is required by the unchanged chronological constructor monitor. To resume an incomplete native cohort, keep its existing scratch directory and run the original command with its original registered seeds:

```text
python -B -u -m fkc048.run confirmatory scratch-fkc048
```

Each arm writes an atomic P12 boundary checkpoint and a terminal archive. Completed arm archives are skipped after identity checks. A partial arm can resume from its matching P12 snapshot. The native runner never reads earlier research archives, candidate queries or assessment results. No policy/version promotion is implied.

To verify the frozen run without repeating it:

```text
python -m zipfile -e fkc048/results/confirmatory.zip scratch-fkc048-verify
python -B -u -m fkc048.assess confirmatory scratch-fkc048-verify scratch-fkc048-report.json
python -B -m fkc048.archive_audit fkc048/results/confirmatory.zip fkc048/results/confirmatory_report.json fkc048/registry/CONFIRMATORY.json scratch-fkc048-audit.json
```

Use fresh output paths. Time measurements can differ. The separate archive audit recomputes the observation partition and native route readouts. The mathematical assessor verifies recorded parent order and proofs and reconstructs all cold scans. Preserve the two distinct reference configurations. The actual v1.8.0 source remains at `325dfea`, and v1.9.0 remains pinned by `a2cd972`.

To reproduce verified preservation from the published branch:

```text
python -B -m fkc048.preserve scratch-fkc048-preserve "G:/내 드라이브/ProtoMind-Archive"
```

This creates and verifies an incremental bundle with prerequisite `e441a4b`, verifies each archive export against its Git blob, and hashes every mirrored file. Upload the exact generated checksum manifest through the Drive API and compare its returned SHA-256. Keep the archive and receipt outside the operational Core.
