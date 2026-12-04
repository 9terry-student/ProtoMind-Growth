# FKC-009 handoff

Start with the [instructions](AGENTS.md), [audit](TAKEOVER_AUDIT.md), [state](EXECUTION_STATE.md), and [results](RESULTS.md). FKC-009 changes endogenous experience generation around the frozen FKC-008 late-stage CARRY vocabulary. It keeps native execution, the FKC-007 behavioral admission rule, and independent evaluation. It carries forward installed definitions only. Learned relations, hypothetical proposals from earlier diagnostics and independent evaluation are outside the live generator.

## Reproduce

Run from the repository root with Python 3.13.2 and NumPy 2.5.3. The phase verifier checks SHA-256 and ZIP integrity and regenerates both readouts from the recorded learner rows apart from diagnostic timing.

```powershell
python -m fkc009.verify
python -m pytest fkc002/tests -q
```

For a new run use fresh output paths. Cohort draw counts are fixed and generator state is independent between prefix and validation. CPU deadlines can change fresh-search sample counts. All recorded admissions reached their available shortlist. The live episode contains no external evaluation input, and it does not learn from the offline cross-stream replay.

```powershell
python -m fkc009.preflight new_opportunity.json
python -m fkc009.trial learner_out
python -m fkc009.readout learner_out e1_summary.json
python -m fkc009.cross_stream learner_out d1_cross_stream.json
```

The [learner archive](results/e1_learner_raw.zip) uses a top-level `learner` directory. It contains both input cohorts, generation metrics, gate traces, snapshots and independently verified witness programs from fresh search. CPU accounting includes live restoration, evaluation, selection, representation and reuse. Historical acquisition, external checks and archive I/O are reported separately from active cycles.

## Open scientific questions

1. The novelty-guided sampler changed exploration and provided isolated marginal evidence. Confirm whether a learner can identify informative contexts whose usefulness persists across independently generated experience streams. If a richer sampler is evaluated, include an unchanged gate and matched fixed sampler, record union coverage and realized reuse, and give the baseline equal acquisition and search CPU.
2. Measure the reproducibility of endogenous utility estimates before adapting admission. A prospective comparison could test a fixed multiple-cohort estimate against a learner that selects among estimates based on their predictive performance on later endogenous work. Pay for that information and keep the exact validity and external capacity assessments fixed.
3. Keep unrestricted bounded reach and realized use alongside the old primitive-four-call reference. All phase gains were outside that old reference. Sustained recursive development, economically beneficial reuse, genuine theory extension, organization and saturation remain separate empirical questions.
