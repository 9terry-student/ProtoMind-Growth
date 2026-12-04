# FKC-014 handoff

Read the [instructions](AGENTS.md), [takeover audit](TAKEOVER_AUDIT.md), [state](EXECUTION_STATE.md), and [results](RESULTS.md). FKC-014 uses authenticated FKC-013 raw learner events. The later evidence consists of the exact same bindings verified by both complete FKC-013 downstream schedules. The fixed fitter, live-scope proof construction and external evaluation have separate outputs.

## Reproduce

Run from the repository root with Python 3.13.2 and NumPy 2.5.3. The verifier checks all SHA-256 records and archive integrity, re-executes the operators and evidence independently, validates the finite proof obligations and reports exact transfer counterexamples.

```powershell
python -m fkc014.verify
python -m pytest fkc002/tests -q
```

Use fresh paths when rerunning. Raw learner outputs archive the measured original and recovered guard sets, predicate definitions, exact labeled scopes and proof chains. The summary freezes the independent probe operations and readouts apart from newly measured assessment CPU.

```powershell
python -m fkc014.preflight opportunity.json
python -m fkc014.recovery recovery_out.json
python -m fkc014.relations recovery_out.json relations_out.json
python -m fkc014.readout recovery_out.json relations_out.json summary_out.json
```

The registered pilot counted broad learner-side opportunity before the final proof novelty filters. An initial deterministic recovery pass lacked a separate old-probe timing field. The archived accounting pass recorded that field. The learned atoms, conditions and native evidence matched by value between passes. A transient logging variable error was corrected before scoring. No registered endpoint was changed.

## Open research decisions

1. Use refitting on new evidence as the fixed control. Measure whether independently diversified native probes improve learned scope, and test stability before replacing a representative on the basis of one observed split. E1 recovered information without improving held-out guard reliability.
2. Preserve proof premise domains explicitly. E2 produced valid finite constructions and localized extrapolation failures to concrete premise counterexamples. A next study could learn informative probe choices from its own proof ambiguities, then verify whether the resulting premises are better supported under genuinely different new constructions.
3. Equal-cost reasoning and direct evaluation remain different questions. At the observed scale the direct subset checks and logical chaining were too short to resolve on the process CPU timer. General theoremhood and runtime gains are unestablished. Retain independent assessment and measured costs if either becomes a target.
