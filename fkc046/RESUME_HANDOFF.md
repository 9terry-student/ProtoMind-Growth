# FKC-046 reproduction and preservation

Start from the [registry](registry/) and [review](REVIEW_RECORD.md). The locked confirmatory trajectory ran to completion. Its verifier ended at a known integrity failure. The separate D1 result must never be substituted for a registered confirmatory verdict.

From the repository root with Python 3.13, replay the frozen seed archives. Use unused output names.

```text
python -B -m fkc046.verify confirmatory fkc046/results/confirmatory
python -B -m fkc046.diagnostic fkc046/results/confirmatory --out scratch-diagnostic.json
```

The first command is expected to reject the recorded parent scope. D1 must accept the three genuine intermediate edges, reject its three forged controls, and reproduce the mathematical record apart from measured timings. A fresh trajectory can be generated with `python -B -m fkc046.run confirmatory <new-scratch-directory> <registered-seed>`. A completed seed produces a gzip written via atomic replacement. Resume by running only seed files absent from scratch. Do not mix the diagnostic results into operational knowledge.

The predecessor Core v1.8.0 remains at `325dfeaa13510ad055cb1334150f73892be9f5e8` and v1.9.0 is byte-identical to the Core in `a2cd972adbfa3c743de31b4fd428f0867a5bcbd5`. Preserve both by their Git revisions. The phase export contains the v1.9.0 files, new research directory and an incremental bundle whose prerequisite is the latter commit.

```text
python -B -m fkc046.preserve <new-staging-directory> "G:/내 드라이브/ProtoMind-Archive"
```

This creates and verifies the bundle, exports byte-identical files and writes a SHA-256 manifest and mirrored copy. It refuses an existing staging or destination directory. To complete or reproduce remote verification, upload the exact manifest bytes through Drive and compare the API's size and SHA-256 checksum with the local file. Stored manifests and receipts refer to a specific archive commit, so later documentation commits need not create a circular digest.

Continue evaluating genuine construction and reconstruction separately. The main follow-up question is whether empirically interacting knowledge can be reconsidered as a system without forfeiting the useful cross-refresh construction paths illustrated here. The present study leaves that question open and preserves the two stable developmental configurations.
