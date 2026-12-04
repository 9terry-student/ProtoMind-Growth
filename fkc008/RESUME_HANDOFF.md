# FKC-008 handoff

Start with the [instructions](AGENTS.md), [state](EXECUTION_STATE.md), [takeover audit](TAKEOVER_AUDIT.md), and [results](RESULTS.md). The study begins with the FKC-007 E2-R1 RAW snapshots. It inherits executable tool definitions and uses the existing adaptive palette, raw experience, behavioral gate and independent finite evaluator. The live trajectory receives no FKC-006 relationship record or external mathematical targets.

## Reproduce

Run from the repository root with Python 3.13.2 and NumPy 2.5.3. The archived process CPU figures were measured on Windows 11.

```powershell
python -m fkc008.verify
python -m fkc007.verify
python -m pytest fkc002/tests -q
```

The phase verifier checks hashes and ZIP integrity, regenerates the E1 readout, replays D1 at full registered support, and verifies the exact D2 audit. New diagnostic timing is excluded from equality checks. The main run recorded 378 successor CPU seconds across nine trajectories. The FKC-007 acquisition is charged separately per trajectory and shared across arms within a lineage. Diagnostic replay and independent verification are outside the learner allocations. The archived E1 launcher obtained inherited CPU totals from the FKC-007 summary column. The current launcher reconstructs the same totals directly from the two authenticated learner archives, so it also avoids opening the historical evaluator summary at setup.

Fresh learner trajectories can be generated with the following commands. Fixed-proposal prefixes reproduce for a given vocabulary and seed. CPU deadline boundaries may produce different successor traces and later vocabularies. D1 and D2 deliberately take the original preregistered frozen source, so pass the committed archive and D1 results to their tools.

```powershell
python -m fkc008.preflight preflight.json
python -m fkc008.trajectory trajectory_out
python -m fkc008.readout trajectory_out e1_summary.json
python -m fkc008.stall fkc008/results/e1_learner_raw.zip d1_stall.json
python -m fkc008.capacity fkc008/results/e1_learner_raw.zip fkc008/results/d1_stall.json d2_capacity.json
```

The raw archive contains full proposal summaries, class witnesses, end-of-cycle corpora, and admission audits. The pre- and post-admission records share the native evaluator. Their terminal table-evaluation counters are cumulative for that evaluator, so use the explicit process-time intervals for phase costs. Archive I/O and verifier overhead are outside live learning. The store size is represented by exact native table-cell counts in the E1 readout. Peak process memory was unmeasured.

## Next research decision

1. Establish whether the late-stage short computations become useful under more informative endogenous experience. First test a fixed, paid change to how experience is sampled at the already developed state. Keep the existing criterion, unchanged exploration control, frozen external evaluation, and repeated post-admission workloads. Verify that the workloads offer headroom outside the primitive four-call reference.
2. If experience alone fails and downstream role prediction remains learnable at useful cost, test whether choosing or learning a utility criterion from earlier cohorts helps on later cohorts. Use an unchanged fixed gate and a matched compute reinvestment control. The learner may revise internal selection criteria while exact validation and experimental success are external.
3. Mathematical theory development and consolidation require their own live intervention. Exact reach preservation in an add-only tool vocabulary cannot justify pruning, criterion migration or saturation claims.
