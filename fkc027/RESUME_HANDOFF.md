# FKC-027 reproduction and handoff

Start from the [registry](registry/) and [results](RESULTS.md). The live learner started from primitives and used its own exact equations to shape further investigations. Recorded cross-window construction reached three dependency edges, and one rule with two such edges shortened a held program. Keep the findings alongside the stronger literal exploration control, near-identical held simplification, complete direct closure and warm reconstruction equivalence.

Verify the archived work from the repository root with Python and NumPy:

```text
python -m fkc027.verify
python -m pytest fkc002/tests -q
```

For a fresh run in a new scratch directory:

```text
python -m fkc027.run learn scratch-fkc027
python -m fkc027.run controls scratch-fkc027
python -m fkc027.parity scratch-fkc027
```

From inside that scratch directory:

```text
python -m zipfile -c run.zip live.json rebuild.json fresh.json literal.json controls.json warm.json
```

From the repository root, verify scientific and accounting equality with the frozen archive:

```text
python -m fkc027.verify --replay scratch-fkc027/run.zip
```

The independent verifier reconstructs the primitive closure and minimum binary-node costs, checks all native trajectories and warm reconstruction, replays schema provenance, verifies each held simplification, and recomputes the metered counters. Replay excludes clock metadata and measured timing. The recorded environment was Windows with Python 3.13.2 and NumPy 2.5.3. Native learning consumes no held inputs, direct closure output, evaluator feedback, or transferred mathematical targets.

The registered exploration exposes real differences between syntactic neighborhoods of equal functions. It does not make general schemas essential to access those differences. Because literal reuse and exact direct construction remain strong, further tuning of rewrite selection on this same scope has limited evidential value. A subsequent experiment needs headroom for a different acquired relation to alter the next viable activity while holding fixed the system and resource accounting.
