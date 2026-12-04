# FKC-017 reproduction and handoff

Start at the repository root with Python and NumPy. The archive records Python 3.13.2 and NumPy 2.5.3 on Windows. Verify the committed artifact digests and independently replay all proofs and registered readouts with:

```text
python -m fkc017.verify
```

To reproduce in a fresh directory:

```text
python -m fkc017.run learner scratch-fkc017
python -m fkc017.run controls scratch-fkc017
python -m fkc017.symmetry scratch-fkc017
```

From inside the scratch directory:

```text
python -m zipfile -c run.zip learner.json controls.json symmetry.json
```

Then run from the repository root:

```text
python -m fkc017.verify --archive scratch-fkc017/run.zip --out scratch-fkc017/summary.json
```

The label-free pilot can be reproduced using `fkc017.context.context` on `fkc017.source.hypotheses()` with carrier size three and the five registered seeds. The native learner output was frozen before running the new direct control and independent comparison. D1 reads only the frozen native FKC-017 output and inherited native candidates. Preserve the three separate archive entries. New timing measurements will vary; exact contexts, memberships, proof semantics and rule observations should agree.

The main constructive finding is that a new observation representation can be selected from known ambiguities and made sufficient for this finite scope. The learner still enumerates the restricted relation. Its compact rule theory has broader reuse across contexts and incomplete coverage. The exact residual of the full four-input family is a single 12-table orbit even after relabeling. Useful future directions include testing whether missing constraints require different contexts or a different representation, and seeking intensional descriptions of acquired relations instead of increasing catalogue size. Whether width-four relations outside the learned key explain the last orbit remains open.
