# FKC-005 handoff

Branch `research/protomind-fkc-005-representation` starts at FKC-004 `8cb45d0`. E1 was locked at `b7242f5`, E2 at `b1a671b`, and the E3 continuation at `fe831bf`. Read the [results](RESULTS.md) and [execution state](EXECUTION_STATE.md). The underlying finite-algebra learner and previous phase directories are preserved.

The highest-priority open issue is whether autonomously admitted operations become components of higher-level relationships and tools. FKC-005 provides a positive control for live tool use in Murskiĭ, a negative result for continued construction after inheritance, and a negative R3_11 concept-admission control. The R/M result is supporting evidence about preserving operational capabilities.

## Reproduction

Run from the repository root on Python 3.13.2 and NumPy 2.5.3. E1 checks the committed FKC-004 learner and assessment archives against their checksums. E3 reads the committed, preregistered E2 learner archive. Its exact outcomes depend on that parent archive.

```powershell
python -m fkc005.history fkc004_abstraction_audit.json
python -m fkc005.operational e1_learner
python -m fkc005.operational_readout e1_learner e1_summary.json
python -m fkc005.headroom headroom_preflight.json --worlds NAND R3_11 T3_000001022 --arities 3 4 --cheap 2 --extended 4
python -m fkc005.construction e2_learner
python -m fkc005.construction_readout e2_learner headroom_preflight.json e2_summary.json
python -m fkc005.transfer_readout preflight tool_transfer_headroom.json 5 2 4
python -m fkc005.transfer e3_learner
python -m fkc005.transfer_readout summarize e3_learner tool_transfer_headroom.json e3_summary.json
python -m pytest fkc002/tests -q
```

The result ZIPs contain internal directories `operational`, `construction` and `tool-transfer`. Use these after extracting the [archives](results/) to reproduce the recorded readouts. All ZIPs passed CRC. The E2 and E3 readouts reproduced exactly apart from evaluation timing, and the E1 retained-ID partitions and interaction counts checked against the archived results. The historical FKC-002 test suite passed all 18 tests. Learning is bounded by process CPU and can vary between runs. The E2 and E3 opportunity checks quantify minimum expression size independently, before the corresponding learning trials. Keep the evaluator and its outputs outside the learning process. [Result checksums](results/SHA256SUMS)
