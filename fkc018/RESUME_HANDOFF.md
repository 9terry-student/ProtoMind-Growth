# FKC-018 reproduction and handoff

Use the repository root with Python and NumPy. The archive records Python 3.13.2 and NumPy 2.5.3 on Windows. Check and independently reproduce the committed scientific readout with:

```text
python -m fkc018.verify
```

For a fresh run, create a new scratch directory through the learner command and run the stages in order:

```text
python -m fkc018.run learner scratch-fkc018
python -m fkc018.run controls scratch-fkc018
python -m fkc018.compound learner scratch-fkc018
python -m fkc018.compound controls scratch-fkc018
```

From inside the scratch directory:

```text
python -m zipfile -c run.zip learner.json controls.json compound.json compound_controls.json
```

Back in the repository root:

```text
python -m fkc018.verify --archive scratch-fkc018/run.zip --out scratch-fkc018/summary.json
```

The base learner uses the authenticated FKC-017 native learner entry only. The D1 learner reads the FKC-018 native clause and experience record. Reference closure and correctness labels remain outside both. Timings can vary. The formula grammar, support, context choices, exact closure, witnesses, compounds and bounds must reproduce. The initial opportunity count can be recovered with `fkc018.theory.source_types(3, 4, fkc018.source.inherited())`. The first proof prefix and all prior evidence remain frozen. The cold proxy charges native reconstruction of the earlier relation catalogue and the needed individual-clause builds. Independent scientific replay has its own cost.

Preserve the failed individual-closure restriction, the negative comparative timing and the earlier symmetry finding. The compact anchor shows that individually inconclusive clauses can cooperate as inductive knowledge. Pair-based consolidation yielded useful proofs on fresh bases and still left unresolved cases. The next open question is how to retain broad deductive utility without materializing hundreds of compounds or all their coordinate variants. Any future intensional representation or reuse study should preserve the fixed primitive-only closure baseline and compare exact witnesses separately from upper bounds. The FKC-017 residual is still available as a diagnostic alongside new experiences, without making it a target.
