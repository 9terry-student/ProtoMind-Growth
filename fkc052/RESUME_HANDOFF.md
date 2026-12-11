# FKC-052 handoff

Read [design](DESIGN.md), [registration](registry/CONFIRMATORY.json), [findings](RESULTS.md), [review](REVIEW_RECORD.md) and the [execution record](EXECUTION_STATE.md). The branch starts at FKC-051 `0878448`. Core v1.8.0 and v1.9.0 remain available at `325dfea` and `a2cd972`. The FKC-049 whole-pool and FKC-050 priority references remain frozen.

Use Python 3.13 for the ordered constructor monitor. To resume registered arms in the original scratch directory:

```text
python -B -u -m fkc052.run confirmatory scratch-fkc052
```

The runner skips completed checkpoint and arm archives that match the registered identity. An interrupted arm can resume from the P8 common checkpoint. Each experimental archive separately captures the exact endogenous pre-gate checkpoint and actual ordered constructor input. The scientific archive and assessment never re-enter acquisition. This study's interface passes generated forms through the existing gate, and lets the same native mathematics and whole-pool reconsideration decide their fate.

To assess the frozen results without rerunning native trajectories:

```text
python -m zipfile -e fkc052/results/confirmatory.zip scratch-fkc052-verify
python -B -u -m fkc052.verify confirmatory scratch-fkc052-verify scratch-fkc052-report.json
python -B -m fkc052.diagnose scratch-fkc052-verify scratch-fkc052-subsumption.json
python -B fkc052/review/separate_review.py scratch-fkc052-verify --registry fkc052/registry/CONFIRMATORY.json --report fkc052/results/confirmatory_report.json
```

Use fresh output paths. Locked assessment and descriptive subsumption replay have separate costs and purposes. The initial pilot predates exact pre-gate checkpoint capture and is exploratory only. The final pilot archives support the pre-lock controls.

Reconstruct the preservation export from the final research branch:

```text
python -B -m fkc052.preserve scratch-preserve052 "G:/내 드라이브/ProtoMind-Archive"
```

Verify the incremental bundle against `087844839480c0f93c9fa46c5382f2d53d317c0e`. The export checks exact committed bytes and local Drive SHA-256. Read back each mirrored file's Drive SHA-256 and the separately API-uploaded checksum manifest. Follow the external preservation receipt for exact cloud identities.
