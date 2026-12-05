# FKC-023 reproduction and handoff

Use the repository root with Python and NumPy. The native artifacts keep learned tables, complete witness or obstruction records, both prior cutoff controls, partial exact controls and downstream implications. Replay independent verification with:

```text
python -m fkc023.verify
```

For a fresh run use an unused scratch directory:

```text
python -m fkc023.run learn scratch-fkc023
python -m fkc023.run controls scratch-fkc023
python -m fkc023.parity scratch-fkc023
python -m fkc023.implications scratch-fkc023
```

From inside the scratch directory:

```text
python -m zipfile -c run.zip native.json controls.json parity.json implications.json
```

From the repository root:

```text
python -m fkc023.verify --archive scratch-fkc023/run.zip --out scratch-fkc023/summary.json
```

Scientific outputs are deterministic. Timings can vary. The verifier reconstructs the carrier truth table, minimal feature evidence, native requests, primitive realizability witnesses, exact negative graph certificates, and held-out implications. The full prior construction cutoff can be reproduced independently through FKC-022. The expected full-rank-six result in FKC-023 is a compact exact generative and membership rule. The exact number of distinct tables remains open.

The causal lesson has two sides. A learned structural principle supplied the hypothesis observables for a further structural discovery and a new constructive method. The same pathway was recoverable cheaply from the primitive. The local implication catalogue was valid and had no measured transfer on the specified held cohort. Preserve both results before testing whether a more abstract representation can transport obligations between scopes in a later phase.
