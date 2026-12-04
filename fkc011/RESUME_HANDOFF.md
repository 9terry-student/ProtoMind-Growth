# FKC-011 handoff

Read the [instructions](AGENTS.md), [takeover audit](TAKEOVER_AUDIT.md), [execution state](EXECUTION_STATE.md), and [results](RESULTS.md). The experiment starts from the authenticated FKC-010 LATE snapshots. It preserves acquired definitions, separates active and dormant availability, and crosses that policy with an unchanged positive threshold under two different utility scopes.

## Reproduce

Run from the repository root using Python 3.13.2 and NumPy 2.5.3. The archived CPU measurements are from Windows 11. The verifier checks SHA-256 and ZIP integrity, independently verifies the admission witnesses, executed workloads, and combined masked repertoires, and reproduces both readouts apart from new assessment timing.

```powershell
python -m fkc011.verify
python -m pytest fkc002/tests -q
```

Use fresh paths for new live runs. The size-matched diagnostic reads the original E1 archive to recover its mask cardinalities. The time cap can affect the number of uncued draws. Neither main nor diagnostic episodes access independent results while learning.

```powershell
python -m fkc011.preflight opportunity.json
python -m fkc011.trial learner_out
python -m fkc011.readout learner_out e1_summary.json
python -m fkc011.mask_control fkc011/results/e1_learner_raw.zip d1_raw.json d1_mask_control.json
```

Raw archives contain the generated work, exact native decision traces, observed candidate evidence, snapshots, actual retrieval and compiled requests, representative functions and observed process CPU. The original extractor and strictly positive gate remain available. The FKC-011 gate uses the active alphabet when it looks for short witnesses, and its redundancy check includes all original stored definitions. Dormant symbols are retrieved temporarily when an already generated request names them.

## Open research questions

1. Determine whether it pays to keep an organization certificate over several admission and exploration episodes. Compare retained and freshly built certificates and a no-organization control. Charge recomputation, changed libraries, and retrieval. Look for preserved capability and developmental benefit under changing demand before allowing the learner to select when to reorganize.
2. Evaluate whether repeat-aware tools have robust value in seen and changing contexts, using actual independent long-form work and measured resource costs. The isolated useful tool here does not justify automatic criterion adaptation. Recurring relationships between tools and representation of a unified theory remain different questions.
3. Test genuine deeper preservation, discoverability of dormant definitions, and theoretical organization independently. Current evidence concerns exact bounded reach, named retrieval and a limited program workbench. It cannot support deletion or a claim of general theoretical equivalence.
