# FKC-049 handoff

Use Python 3.13 and the dedicated research branch. Read the [design](DESIGN.md) and [registered protocol](registry/CONFIRMATORY.json). The registration pins the bounds, cohorts, code and decision endpoints. Prior Core releases v1.8.0 and v1.9.0 remain at their historical commits, `325dfea` and `a2cd972`. No official Core version is introduced.

Resume missing arms in an existing scratch directory with:

```text
python -B -u -m fkc049.run confirmatory scratch-fkc049
```

The common seed checkpoint and each complete arm use atomic gzip archives. The runner skips completed arms with matching identity and protocol. An interrupted arm can restart from its frozen P12 prefix. The only long-lived reconsideration evidence inside the experimental arm is one exact-context fingerprint. Its audit records are write-only and never enter a Core checkpoint. The published branch contains every completed arm.

To replay the locked assessment without rerunning the learner:

```text
python -m zipfile -e fkc049/results/confirmatory.zip scratch-fkc049-verify
python -B -u -m fkc049.verify confirmatory scratch-fkc049-verify scratch-fkc049-report.json
```

Descriptive costs, cases and post-closure proofs can be rebuilt with `python -B -m fkc049.summarize fkc049/results/confirmatory_report.json scratch-fkc049-verify scratch-fkc049-description.json`. Use fresh paths for both reports. Runtime fields naturally vary. The original pilot ZIP predates the arm-binding correction and is historical exploratory evidence. Use `pilot.zip` for the pre-lock controls. Those controls include one untouched uninterrupted pilot repetition and fixtures that never enter the learner.

To rebuild the preservation export from the final branch:

```text
python -B -m fkc049.preserve scratch-preserve049 "G:/내 드라이브/ProtoMind-Archive"
```

The bundle prerequisite is `05faff3`. Verify the mirrored manifest and each file against its SHA-256. Upload the manifest through the Drive API and compare the returned digest. Keep publication records outside execution. See the preservation receipt for the verified cloud paths.

The evidence-cut isolates the extractor channel. The old execution cache remains present and useful to execution, and tools and laws retain prior dependencies. Linked revision conservatively reconsiders all law pools under a finite per-refresh work budget. Neither operation tests complete erasure of an informational dependency, revision of observations by the native Core, or a global stopping guarantee.
