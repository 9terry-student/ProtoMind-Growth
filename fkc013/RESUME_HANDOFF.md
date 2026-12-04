# FKC-013 handoff

See the [research instructions](AGENTS.md), [takeover audit](TAKEOVER_AUDIT.md), [execution state](EXECUTION_STATE.md), and [results](RESULTS.md). The source is the authenticated FKC-012 E2-R1 BALANCED learner history and its mature tools. FKC-013 supplies no named mathematical property to the learner. The implicit mathematical bias is the fixed equality grammar and up-to-two-literal guard class.

## Reproduction

Run from the repository root using Python 3.13.2 and NumPy 2.5.3. Archive verification checks SHA-256 and ZIP integrity, independently executes the archived training and downstream observations, verifies the formulas and held-out cases, and reproduces both readouts by value excluding fresh assessment CPU.

```powershell
python -m fkc013.verify
python -m pytest fkc002/tests -q
```

Use fresh paths for new runs. The D1 calculation deliberately uses the hashed enrolled archives, regardless of new live results. Live process timing may change with the host.

```powershell
python -m fkc013.preflight opportunity.json
python -m fkc013.experiment e1_raw.json
python -m fkc013.readout e1_raw.json e1_summary.json
python -m fkc013.limits fkc013/results/e1_learner_raw.zip fkc013/results/e1_summary.json d1_limits.json
```

The raw learner archive contains all training ledgers, generated operators, anonymous predicates, fitted guards and every exact subsequent trial. Independently generated challenge tables and their exception ledgers reside only in the E1 evaluator summary.

## Open decisions

1. Test whether additional learner-generated operator evidence or preserving training-equivalent probes improves specificity. Measure transfer with both roles unseen and retain disjoint permutation orbits. The lack of essential-panel signature collisions does not license broader conjunctions by itself.
2. Before using guards in an exhaustive closure, compare their paid value when verification itself is a bottleneck. Include cheap frequency ordering and the ability to reinvest direct-test savings. Retain negative evidence and validate each accepted binding, even when the learner reuses a condition across families.
3. Investigate whether a verified condition can support construction of further conditional laws or true explanations. Exact finite screening, prediction, and paid ordering remain separate from deductive necessity and general theoretical consolidation.
