# FKC-006 handoff

The branch `research/protomind-fkc-006-tool-relations` starts from FKC-005 `3b90d38`. E1 was locked at `9d1c83e` and E2 at `e7b77d6`. Start with the [results](RESULTS.md), [phase state](EXECUTION_STATE.md) and [FKC-005 handoff](../fkc005/RESUME_HANDOFF.md). The scheduled construction experiment uses native term sampling, exact table execution and the same concept admission gate. Its separate relationship store does not modify the old completion engine or phase records.

## Reproduction

Run from the repository root using Python 3.13.2 and NumPy 2.5.3. No historical files outside this repository are required. E1 verifies the committed FKC-005 source archive. E2 reconstitutes the exact E1 exposure record and checks the committed E1 learner ZIP before resuming.

```powershell
python -m fkc006.experiment learner_out
python -m fkc006.readout learner_out fkc006/results/parent_capacity_preflight.json e1_summary.json
python -m fkc006.continuation inheritance_preflight.json --preflight
python -m fkc006.continuation inheritance_out
python -m fkc006.continuation_readout inheritance_out fkc006/results/parent_capacity_preflight.json e2_summary.json
python -m pytest fkc002/tests -q
```

The recorded learner outputs are the inner directories `learner` and `inheritance` in the [E1 ZIP](results/e1_learner_raw.zip) and [E2 ZIP](results/e2_learner_raw.zip). Substitute them for the output directories to regenerate the recorded readouts. The ZIPs passed CRC and both readouts reproduced by JSON value apart from new assessment timing. The FKC-002 suite passed all 18 tests. E2 deliberately uses the archived E1 source, even if E1 is rerun. Process CPU timings may vary across runs. [Hashes](results/SHA256SUMS)

## Open distinctions

1. Murskiĭ relationships show verified transfer to unused bindings and a measurable benefit from retaining the outcomes. Their primitive implications were already accessible to the old decision procedure.
2. The relation store remained useful when the original proof vocabulary lost all inherited tool names. Native concept admission produced no new tool even after matched opportunities.
3. Both the native FKC-005 probe and the FKC-006 controlled sampler lost semantic coverage with inherited tools at the registered resource allocations. Future work should measure whether endogenous choice of tools and relationship-guided construction can preserve diversity.
