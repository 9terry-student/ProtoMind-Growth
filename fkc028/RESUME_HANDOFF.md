# FKC-028 reproduction and handoff

Read the [registry](registry/) and [results](RESULTS.md). FKC-028 established a reusable proof for closure of admissible program families and preserved negative evidence about comparative discovery and reconstruction. Keep the boundaries between exact membership, local closure, actual executable obstructions and closure of arbitrary substitutions. The new rule is a primitive-derived diagnostic with a supplied hypothesis form, separate from the prior fixed live learner.

From the repository root with Python and NumPy, verify the frozen records:

```text
python -m fkc028.verify
python -m pytest fkc002/tests -q
```

To reproduce in a new scratch directory:

```text
python -m fkc028.run learn scratch-fkc028
python -m fkc028.run direct scratch-fkc028
python -m fkc028.shared scratch-fkc028
```

From inside that scratch directory, package the records:

```text
python -m zipfile -c run.zip native.json direct.json shared.json
```

From the repository root, compare with the frozen archive:

```text
python -m fkc028.verify --replay scratch-fkc028/run.zip
```

The independent verifier starts from scalar carrier arithmetic. It rebuilds the unrestricted same-rank universe, checks native source equality and refutation, verifies direct and certified continuation work, audits composition of conditions and checks the absence of source overlap with held roles. In the held diagnostic it tests every subset of the carrier containing a candidate element and confirms every recorded executable obstruction. The comparison excludes timing and clock metadata. The recorded environment was Windows, Python 3.13.2 and NumPy 2.5.3.

A future live study can use the principle when its closure proof changes which question can feasibly be investigated. A larger archive, higher arity or cheaper guard matching alone would give little evidence. Carry forward the fact that primitive-only recovery of the present structural law is inexpensive and that complete direct family computation matched the new constructions in the registered scope.
