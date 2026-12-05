# FKC-025 reproduction and handoff

FKC-025 tested a fixed refinement and continuation loop on finite observations in the existing three-element algebra. It established that learned blocking patterns determine when universal defaults fail and can found later conditional investigations. Parent constraints reduce the cost of rebuilding at the same child contexts. Direct closure remains the strongest complete control on these small fields. Preserve that outcome, the 30 abstentions, the matched rebuilding result, and the original FKC-024 separation between binary expressivity and failure to find a default.

From the repository root with Python and NumPy, run:

```text
python -m fkc025.verify
python -m pytest fkc002/tests -q
```

The verifier checks the archive hashes, replays the pilot, independently reconstructs each projected relation from the primitive table, verifies the predecessor generative law, and replays each native oracle ledger, proof, child selection and frozen decision. The evaluator has no input route into learning.

To reproduce in a new scratch directory, run these commands from the repository root:

```text
python -m fkc025.run learn scratch-fkc025
python -m fkc025.run probes scratch-fkc025
python -m fkc025.run controls scratch-fkc025
python -m fkc025.parity scratch-fkc025
```

From inside the scratch directory, package the four records:

```text
python -m zipfile -c run.zip native.json probes.json controls.json parity.json
```

From the repository root, check scientific equality with the frozen archive:

```text
python -m fkc025.verify --replay scratch-fkc025/run.zip
```

Both archives undergo independent assessment. Timing readings are excluded from the deterministic comparison and kept in the raw archives. The recorded environment was Windows with Python 3.13.2 and NumPy 2.5.3. Scratch files are never read by the learner other than native evidence prepared by earlier stages of its own run.

The pilot and experiment exposed enough scope for finite conditional construction. It remains unclear whether the same learning principle can act over knowledge with different semantics, or on discovery problems where closure no longer cheaply answers all queries. Before committing to another mechanism, identify such an opportunity and establish that the acquired knowledge could make a causal difference. Both native routes in FKC-025 ultimately expose finite partial feasibility. The case for broad theory induction requires an independent demonstration. Full rank-six cardinality remains open and need not determine the next phase.
