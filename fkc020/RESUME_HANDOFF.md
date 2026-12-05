# FKC-020 reproduction and handoff

Use the repository root with Python and NumPy. The native archive stores runtime metadata, generated bases, full primitive traces, recipe snapshots, and full control and comparator measurements. Verify committed artifacts and independently reconstruct the scientific result:

```text
python -m fkc020.verify
```

For a fresh run use an unused scratch directory:

```text
python -m fkc020.run learner scratch-fkc020
python -m fkc020.run probe scratch-fkc020
python -m fkc020.run controls scratch-fkc020
python -m fkc020.parity scratch-fkc020
```

From inside the scratch directory:

```text
python -m zipfile -c run.zip learner.json probes.json controls.json parity.json
```

From the repository root:

```text
python -m fkc020.verify --archive scratch-fkc020/run.zip --out scratch-fkc020/summary.json
```

The learner opens authenticated native entries only. It has no route to probe outcomes or direct answers. Probes evaluate immutable snapshots, and controls are run after the learner is frozen. Scientific outputs are deterministic. Clocks and timings may vary. The independent evaluator reconstructs the clause universe, pilot, every selected context, all paid product traces, saturation certificates, recipe provenance and the cold and exact controls.

Keep the concrete cross-episode proof, the lack of a durable advantage of recency-based retention, and the nonmonotone checkpoint results together. The two sound but loose theory bounds provide legitimate scope examples for future work. The evidence suggests that knowing when to reuse a proof procedure may matter more than storing additional procedures. A subsequent study should establish the value of context-dependent retrieval against a fresh primitive agenda before introducing new adaptive machinery. The present phase makes no claim of saturation or general inefficiency of acquired knowledge.
