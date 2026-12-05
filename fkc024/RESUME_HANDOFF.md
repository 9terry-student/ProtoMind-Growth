# FKC-024 reproduction and handoff

Use the repository root with Python and NumPy. The archive keeps the authenticated-source-derived constraints, full native challenge terms and witnesses, direct comparisons, extensional rule failures, and distinct-head tests. Independently replay the scientific readout with:

```text
python -m fkc024.verify
```

For a fresh run in an unused scratch directory:

```text
python -m fkc024.run learn scratch-fkc024
python -m fkc024.run controls scratch-fkc024
python -m fkc024.heads scratch-fkc024
```

From inside that scratch directory:

```text
python -m zipfile -c run.zip native.json controls.json heads.json
```

Then from the repository root:

```text
python -m fkc024.verify --archive scratch-fkc024/run.zip --out scratch-fkc024/summary.json
```

The timings may vary. All learned models, native queries, complete primitive verdicts, and constructive witnesses should reproduce. The evaluator verifies native relation projections, exact pair descriptions, the universal-fill criterion, and output counterexamples by separately computing primitive semantics. Inherited and cold paths are both preserved.

The completion rule is reusable across constraints with verified defaults. The nine binary-exact relations without defaults and the 148 cases missing higher-order distinctions remain distinct obstacles. Preserve both sets when assessing later acquisition mechanisms. The new support and output comparison principles establish broader deductive use of acquired representations. They leave sustained cumulative development and the need to retain expensive knowledge open.
