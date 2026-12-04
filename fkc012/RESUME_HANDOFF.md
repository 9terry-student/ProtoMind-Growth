# FKC-012 handoff

Start with the [research instructions](AGENTS.md), [takeover audit](TAKEOVER_AUDIT.md), [execution state](EXECUTION_STATE.md), and [results](RESULTS.md). The experiments start from authenticated FKC-011 learner histories. Reversible organization and relational construction are measured separately. Evaluator-only challenge operations, observations from the pilot, and frozen closure results do not enter live decisions.

## Reproduce

Run from the repository root with Python 3.13.2 and NumPy 2.5.3. The verifier checks archive membership and hashes and reproduces independent readouts by JSON value apart from new assessment timing.

```powershell
python -m fkc012.verify
python -m pytest fkc002/tests -q
```

Use fresh paths for newly timed experiments. Fixed seeds, bootstrap exposure, scope and decision rules are recorded. CPU-window termination can change how much work is performed on a new host.

```powershell
python -m fkc012.preflight opportunity.json
python -m fkc012.persistence e1_raw.json
python -m fkc012.readout E1 e1_raw.json e1_summary.json
python -m fkc012.direction e2_raw.json
python -m fkc012.readout E2 e2_raw.json e2_summary.json
python -m fkc012.direction e2_r1_raw.json --registry fkc012/registry/E2_R1_OPPORTUNITY.json
python -m fkc012.readout E2 e2_r1_raw.json e2_r1_summary.json --registry fkc012/registry/E2_R1_OPPORTUNITY.json
```

## Open scientific decisions

1. Retain organization decisions across unchanged typed inventories when organization is otherwise justified. The search-only comparison does not license full-time organization. Test a targeted use for existing certificates in a different endogenous work mix before adding a new developmental policy.
2. Prefer fixed directional controls when testing conditional structural generalization. Use positive and negative exact binding experience to find experiment-agnostic ways to qualify the role of an operator in a relationship. Confirm that learned conditions predict previously untested compositions. Keep stock closure, transfer, and genuinely new theory separate.
3. A future trial of anonymous dormant retrieval needs tasks for which the active vocabulary alone is insufficient or measurably more costly. Qualify that opportunity without supplying dormant identities or known answers. The one-call null in FKC-012 cannot answer the general retrieval question.
