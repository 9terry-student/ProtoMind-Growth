# FKC-007 handoff

Read the [research instructions](AGENTS.md), [execution state](EXECUTION_STATE.md), [registered experiments](registry/), and [results](RESULTS.md). FKC-007 addresses the Murskiĭ lineage only and retains the existing world and tool implementation. The experiments varied construction allocation and admission as separate, modest interventions. The original compression criterion remains available.

## Reproduction

Run from the repository root. The original assays used Python 3.13.2 and NumPy 2.5.3 on Windows 11, with process CPU accounting. No external research files are required.

```powershell
python -m fkc007.verify
python -m pytest fkc002/tests -q
```

The verifier checks SHA-256 and ZIP CRC, then reconstructs all independent readouts by JSON value apart from assessment timing. For new learner runs, use fresh output directories. The E2 studies always take the authenticated, preregistered E1 archive as their input. Fresh CPU-capped runs can stop at different sample counts.

```powershell
python -m fkc007.experiment learner_out
python -m fkc007.readout learner_out fkc007/results/headroom_preflight.json e1_summary.json
python -m fkc007.abstraction fkc007/results/e1_learner_raw.zip abstraction_out
python -m fkc007.abstraction_readout fkc007/results/e1_learner_raw.zip abstraction_out e2_summary.json
python -m fkc007.abstraction fkc007/results/e1_learner_raw.zip abstraction_r1_out --registry fkc007/registry/E2_R1_OPPORTUNITY.json
python -m fkc007.abstraction_readout fkc007/results/e1_learner_raw.zip abstraction_r1_out e2_r1_summary.json --registry fkc007/registry/E2_R1_OPPORTUNITY.json
```

## Open questions

1. Determine whether the new executable abstractions persist as useful knowledge when future experience changes. Construct an endogenous workload and sufficient discovery headroom before fixing thresholds. Charge selection, construction, table representation, and reuse at the observed workload.
2. Direct equality checks and endpoint fragments did little for later knowledge construction here. A distinct hypothesis is that experience can organize tools by their useful contexts or predictable effects and thereby guide the formation of more general abstractions. Test for nonredundant opportunities before running this hypothesis. A test of theory extension would need a separate valid generator and diagnostic.
3. The behavior criterion is a costly pilot. Replicate across independent experience cohorts within the same foundational domain before proposing a permanent gate. Keep both inexpensive computational capabilities and coverage as outcomes.
