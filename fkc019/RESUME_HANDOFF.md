# FKC-019 reproduction and handoff

Use the repository root with Python and NumPy. The archive includes the exact runtime versions, stage clocks, proof traces and experimental configurations. Independently replay the archived conclusions with:

```text
python -m fkc019.verify
```

For a fresh run in an unused scratch directory:

```text
python -m fkc019.run learner scratch-fkc019
python -m fkc019.run controls scratch-fkc019
```

From inside that scratch directory:

```text
python -m zipfile -c run.zip learner.json controls.json
```

From the repository root:

```text
python -m fkc019.verify --archive scratch-fkc019/run.zip --out scratch-fkc019/summary.json
```

The learner reads only authenticated native source entries. The control runs after the learner is frozen. The independent checker verifies the full recursive ledger, both flattening tests against the oriented bank, fresh seed construction, positive term witnesses, and demand-driven closures. Timing is allowed to vary. Learned theory models, parent identities, inductive counterexamples, inference bounds and direct exact answers must reproduce.

The fixed constructor produced genuine mixed theory structure and showed limits of an unguided parent-selection policy. Preserve the paired transfer losses, marginal utility diagnostic, and speed advantage of exact closure when term witnesses are needed. The demand-driven result justifies investigating when learned abstractions can help ask better questions or supply new constructive procedures. It gives no reason to exhaustively enlarge the bank. The proof-prefix gap and the fact that all tested demand-driven bounds happened to be exact are distinct questions for future work.
