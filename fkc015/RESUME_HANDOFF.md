# FKC-015 handoff

Start with the [instructions](AGENTS.md), [takeover audit](TAKEOVER_AUDIT.md), [state](EXECUTION_STATE.md), and [results](RESULTS.md). FKC-015 begins with the raw FKC-014 recovered proof catalogue and its known operators. No previous evaluator tasks or negative constructions enter the learning process. Its own E1 counterexamples become repair evidence and its E2 native closure is an explicit certificate with independently verified primitive witnesses.

## Reproduce

The phase was executed on Python 3.13.2 and NumPy 2.5.3. Run from the repository root.

```powershell
python -m fkc015.verify
python -m pytest fkc002/tests -q
```

For a fresh timed run, use fresh paths below. Evidence, controlled scopes and proposal rules are set in the registry. A timed run can produce a different probe stream. The proof follow-up uses the original registered E2 learner archive, even if the E2 study is rerun.

```powershell
python -m fkc015.preflight opportunity.json
python -m fkc015.probes e1_raw.json
python -m fkc015.scopes e1_raw.json e2_raw.json
python -m fkc015.readout e1_raw.json e2_raw.json summary_out.json
python -m fkc015.composition fkc015/results/e2_learner_raw.zip d1_out.json
```

The verifier compares all independent results by JSON value apart from freshly measured independent or follow-up timing. It independently closes the primitive executable universe via scalar table composition. Early readout attempts had two tooling errors in a configuration import and optional stock essentiality metadata. Both were corrected before the archived independent readout. Neither native episode, registered scope nor acceptance criterion changed.

## Open decisions

1. Treat complete term-operation certificates as a strong fixed baseline when feasible. Larger arities or several primitives can make them expensive. Qualify scope size and proof headroom before extending this approach.
2. Look for informative native proposals in settings where direct closure is infeasible. The tested feedback weighting tied uniform mutation in the present finite domain. Compare any replacement against uniform mutation, direct verification, and the best available bounded closure at matched CPU.
3. Maintain the distinction between earlier proof domains and new conditional repairs. A new scope proved here concerns every ternary term operation in one specific algebra. It is not evidence for arbitrary operator tables, a universally useful repair policy, or inter-domain theory fusion.
