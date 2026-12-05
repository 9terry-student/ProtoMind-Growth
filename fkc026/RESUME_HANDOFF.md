# FKC-026 reproduction and handoff

FKC-026 learned behavioral distinctions between executable contexts and exact recurrences for trace populations in a separate, same-algebra workload. It demonstrated a new kind of derived knowledge. The same results appeared in primitive-only learning and in replay with a reconstructed or retained prerequisite. Behavioral refinement corrected coarser observations without reducing the graph below the raw maps. Keep both negative results with the exact certificates.

From the repository root with Python and NumPy, verify the frozen record:

```text
python -m fkc026.verify
python -m pytest fkc002/tests -q
```

To reproduce the data in a new scratch directory, use:

```text
python -m fkc026.run learn scratch-fkc026
python -m fkc026.run controls scratch-fkc026
```

From inside that scratch directory, build the archive:

```text
python -m zipfile -c run.zip retained.json reconstructed.json primitive.json controls.json
```

Then compare it with the frozen archive from the repository root:

```text
python -m fkc026.verify --replay scratch-fkc026/run.zip
```

The verifier checks artifact hashes, prior law authenticity and exact carrier semantics, then uses an independent scalar execution graph and pair refinement to verify every new finite proof. Independent exact propagation and literal short-word enumeration check the counts. Rank modulo a prime verifies the observed minimal vector recurrence degrees. The fresh native and control data should match excluding timing and clock metadata. The reference environment was Windows with Python 3.13.2 and NumPy 2.5.3.

The registries define the alphabet, generated fields, observational boundary, construction caps and numerical controls. Preserve the disjoint pilot as an opportunity diagnostic. Evaluation lengths and primitive assessment have no feedback path into learning. The arithmetic proof covers the exact registered trace language. It does not determine full-rank-six term-family cardinality.

A subsequent investigation needs an independently justified opportunity where acquired knowledge changes which operations the learner can perform or unlocks a different kind of discovery, with more headroom than the small raw behavioral graphs used here. Preserve the effective primitive-only recurrence as a control. Distinguish successful mathematical construction, efficient numerical reuse, representation transfer, and historical dependence.
