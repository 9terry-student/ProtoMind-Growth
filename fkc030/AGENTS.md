# FKC-030 phase guide

FKC-030 investigates cumulative construction, knowledge compilation, and evaluation-criterion limits in pure `{S, K}` combinatory logic on branch `research/protomind-fkc-030-cumulative-construction`, descended from verified FKC-029 commit `83526404961c323d2d2f69732fd017a4f8a4db50`.

## Layout

- `registry/` — prospectively committed protocol registrations (`E1_COMPILATION_AND_REUSE.json`, `E2_EVALUATION_AND_SCHEDULING.json`, `E3_CUMULATIVE_AND_DIAGNOSTICS.json`, `REGISTRATION_SHA256SUMS`). Do not alter after execution.
- `sk_core.py` — pure `{S, K}` reduction engine with representation-invariant semantic lambda-depth parity and explicit abstain-reason tracking.
- `sk_learner.py` — fixed cold-start learner, schedulers (`fifo`, `bucket`, `interleaved`), matched controls, wall-clock benchmark, and diagnostics (`D1`–`D6`).
- `run.py` — executes E1, E2, E3, and diagnostics deterministically, writes `e1.json`, `e2.json`, `e3.json`, `summary.json`, and optional `--package` archive (`run.zip`, `summary.json`, `SHA256SUMS`).
- `verify.py` — independent verifier checking `SHA256SUMS`, every `summary.json` field, `U_hard` exclusion from `RawSK_{<=7}`, proof DAG replay from `{K, S}`, budget integrity, all verdict formulas (`H1`–`H6`), and optional `--replay`.

## Boundaries

- `FKC-001` through `FKC-029` remain strictly untouched.
- Zero external domain knowledge, target combinators, or evaluator inventories enter any learner.
- Non-gradient CPU symbolic research only.
