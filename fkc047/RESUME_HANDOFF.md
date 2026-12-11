# FKC-047 reproducibility and handoff

Read the [design](DESIGN.md), [registration](registry/CONFIRMATORY.json), [review](REVIEW_RECORD.md) and [execution record](EXECUTION_STATE.md). Keep the frozen FKC-046 failure and D1 diagnostic as separate historical verdicts.

Use Python 3.13. The constructor capture uses per-code `sys.monitoring`. Use fresh scratch output paths for verification or exports. To reproduce a registered seed:

```text
python -B -u -m fkc047.run confirmatory scratch-fkc047 47111
```

Each arm and the P15 common checkpoint are atomic gzip records with the SHA-256 fingerprint of the registered plan. A resumed command skips completed matching arms and checks the plan identity of the common checkpoint. Do not mix exploratory seeds or old code with the official cohort.

Verify the eight result artifacts against [results/SHA256SUMS](results/SHA256SUMS) before replay. The phase archives contain the scratch tree without scientific inputs being fed back into the Core. Extract the desired archive and run the independent assessor on that tree:

```text
python -m zipfile -e fkc047/results/confirmatory.zip scratch-verify047
python -B -u -m fkc047.verify confirmatory scratch-verify047 --out scratch-047-report.json
python -m zipfile -e fkc047/results/pilot.zip scratch-pilot047
python -B -u -m fkc047.verify pilot scratch-pilot047 --out scratch-047-pilot.json
```

The descriptive recovery analysis can be rebuilt with `python -B -m fkc047.anatomy scratch-verify047 fkc047/results/confirmatory_report.json scratch-recovery047.json`. The registered findings are already complete.

The historical 46147 fixture exercises the genuine same-round path and deliberate corruptions. Scientific verification checks ordered source evidence and fork controls, not just repeated native behavior. Both reference Core versions and their separate settings are preserved. The original v1.8.0 is at `325dfea`. The unmodified v1.9.0 implementation is pinned by `a2cd972`. The incremental bundle prerequisite is `11653f9`.

To recreate a preservation mirror from the published FKC-047 branch:

```text
python -B -m fkc047.preserve scratch-preservation047 "G:/내 드라이브/ProtoMind-Archive"
```

The export verifies each file against its Git blob, verifies the bundle and hashes the Drive mirror. Upload the exact final checksum manifest using the Drive API and read back its SHA-256. The result archive and reference Core continue to be separate from learning. A fresh preservation directory must have a different path if one already exists.
