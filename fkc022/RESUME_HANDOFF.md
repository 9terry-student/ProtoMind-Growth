# FKC-022 reproduction and handoff

Use the repository root with Python and NumPy. FKC-022 authenticates the earlier native ternary proof archive. The experimental archive contains the learned action proof, matched-work frontier traces, and the extended control, with exact witnesses only for completed scopes. Independently verify these artifacts with:

```text
python -m fkc022.verify
```

To reproduce in an unused scratch directory:

```text
python -m fkc022.run learn scratch-fkc022
python -m fkc022.run frontier scratch-fkc022
python -m fkc022.extended scratch-fkc022
```

The extended rank-five primitive run took about 50 seconds on the recorded machine. From inside the scratch directory:

```text
python -m zipfile -c run.zip learning.json frontier.json extended.json
```

From the repository root:

```text
python -m fkc022.verify --archive scratch-fkc022/run.zip --out scratch-fkc022/summary.json
```

Scientific outputs are deterministic. Timings may vary. The source inventory and matched-work controls remain frozen. The independent verifier reconstructs exact anchored witnesses with the original primitive and checks effect coverage before crediting a complete family. The full-rank-six partial run has no exact certificate or total-size claim.

The verified action law enables a different way to construct and certify whole term families. The primitive-only local reconstruction of that law is also an important result. The next open causal question concerns a scope where earlier discovered structure cannot be cheaply recreated by a small carrier-level test. A useful study would search for a broader family of checkable structural constructors and isolate their normal acquisition cost before making any claim of sustained cumulative development. Preserve FKC-021 deferred replay and theoretical-gap selection as their own strong bounded-construction controls.
