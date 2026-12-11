# FKC-051 reproducibility and handoff

Use Python 3.13 and the dedicated research branch. Read the [design](DESIGN.md), [registered protocol](registry/CONFIRMATORY.json), [review](REVIEW_RECORD.md) and [execution record](EXECUTION_STATE.md). The branch starts at finalized FKC-050 `84aca6b`. The historical Core v1.8.0 and v1.9.0 versions and the FKC-049 and FKC-050 experiments remain available.

Resume the original scratch directory with the same plan:

```text
python -B -u -m fkc051.run confirmatory scratch-fkc051
```

Each refresh writes an atomic checkpoint with the native state and current operational relationship input and output. The runner skips completed matching snapshots and rehydrates both operational states from the preceding checkpoint. To reproduce a subset of the registered cohort, pass its numeric seed IDs at the end of the command. Keep exploratory seeds separate. Analysis, raw scientific archives and independent proof records are outside native learning.

To assess the frozen cohort without running the learner:

```text
python -m zipfile -e fkc051/results/confirmatory.zip scratch-fkc051-verify
python -B -u -m fkc051.verify confirmatory scratch-fkc051-verify scratch-fkc051-report.json
```

Use a fresh output path for the report. The evaluator validates chronological construction and revision, recreates the exact finite direct endpoint set, and independently replays the sole-source equations and both generalized proof projections. Review metrics and exact replay timings may differ. The measured scope retains one chosen direct proof per endpoint and does not include all tied proofs. Current independent review scope is in the review record.

Rebuild the Git and Drive archive with:

```text
python -B -m fkc051.preserve scratch-preserve051 "G:/내 드라이브/ProtoMind-Archive"
```

The incremental Git bundle requires `84aca6bd6248234ef268c55b64733f78e911f2bd`. The preservation script verifies the bundle and exported Git bytes and checks the mirror against its manifest. Independently verify Drive's stored SHA-256 for every archive file and read back the separately API-uploaded checksum manifest. Use the preservation receipt to locate verified files.
