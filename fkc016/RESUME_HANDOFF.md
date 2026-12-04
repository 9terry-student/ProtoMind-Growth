# FKC-016 reproduction and handoff

FKC-016 inherits the complete ternary operation certificate from the frozen FKC-015 native archive, checked by its SHA-256. The source world and primitives are unchanged. Use the repository root and Python with NumPy. The archived run used Python 3.13.2 and NumPy 2.5.3 on Windows. Verify the archive and regenerate independent conclusions with:

```text
python -m fkc016.verify
```

To reproduce the learner and controls in an unused scratch directory, then independently verify the new run:

```text
python -m fkc016.learner scratch-fkc016
python -m fkc016.direct scratch-fkc016
python -m fkc016.diagnose scratch-fkc016
```

From inside the scratch directory run:

```text
python -m zipfile -c run.zip learner.json direct.json learner_timing.json rank.json
```

From the repository root run:

```text
python -m fkc016.verify --archive scratch-fkc016/run.zip --out scratch-fkc016/summary.json
```

Production commands separate the structural learner, the direct control, and the independent readout. Keep direct closure and evaluator output out of learner inputs. D1 reads only the native E1/E2 artifact and generates tuple closures directly from primitives. The count-only E1 opportunity probe is reproducible with `python -m fkc016.preflight PATH_TO_NEW_JSON`. Before E2 registration the additional feasibility check only counted rank-three relations and relation sizes at widths two and three. It ran no preservation tests. The three frozen study protocols and main numerical record are linked in the [execution state](EXECUTION_STATE.md).

The next unresolved question is whether the learner can construct a coherent structural characterization with a wider simultaneous context or a different form of knowledge. The complete width-three negative result gives an exact lower bound for relation-based separations on these tables. It does not establish that a wider relation family is economical, that the gap requires more arity, or that inherited knowledge improves every wider-scope task. Establish meaningful scope and direct-control costs before any such experiment. Retain the negative portfolio result and the earlier comparison of guided and uniform mutation.
