# FKC-010 handoff

See the [research instructions](AGENTS.md), [takeover audit](TAKEOVER_AUDIT.md), [execution state](EXECUTION_STATE.md), and [results](RESULTS.md). The early states are before the FKC-008 continuation. The late states are the FKC-009 BASE terminal snapshots. Both are authenticated from the historical learner archives.

## Reproduce

Run from the repository root using Python 3.13.2 and NumPy 2.5.3. The verifier checks SHA-256 and ZIP integrity, rebuilds scores from frozen experience, independently checks counterfactual executable witnesses, and tests exact masked repertoires.

```powershell
python -m fkc010.verify
python -m pytest fkc002/tests -q
```

Use fresh paths for new runs. The D2 comparison always takes the enrolled and hashed E1 archives, regardless of whether E1 is run again. Utility conclusions reproduce by JSON value from frozen evidence, apart from newly measured analysis CPU.

```powershell
python -m fkc010.preflight opportunity.json
python -m fkc010.experience experience_out
python -m fkc010.prediction experience_out e1_scored.json
python -m fkc010.verdict e1_scored.json e1_summary.json
python -m fkc010.organization experience_out d1_organization.json
python -m fkc010.reuse d2_fresh_cohorts.json
python -m fkc010.reuse d2_reuse_scope.json --experience fkc010/results/e1_experience.zip --scored fkc010/results/e1_scored.json --cohort d2_fresh_cohorts.json
```

## Research decisions and unresolved issues

1. The novel-construction score was a useful earlier forecasting instrument. At the tested developed state, scope matters. Evaluate repeated-work and factoring objectives separately from novel construction. A live trial can compare a fixed reuse-aware intervention with the existing rule under matched process CPU and independent follow-up work. Preserve contexts in the analysis so niche utility is visible.
2. Individually redundant older active operations justify a prospective reversible ablation of active search choices. Keep source definitions and independently certify retention and live retrieval. Measure the cost of finding omitted knowledge again before treating active redundancy as safe deletion.
3. Only investigate adaptive criterion selection after achieving repeatable predictive labels across independent trajectories and establishing a fixed reuse baseline. The present study neither estimates its cost nor trains it. Delayed value from keeping a discovery, genuinely general conceptual consolidation, and long-run net computation remain open.
