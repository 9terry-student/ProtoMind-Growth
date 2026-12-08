# FKC-031 phase guide

FKC-031 investigates the developmental value of acquired knowledge in pure `{S, K}` combinatory logic on branch `research/protomind-fkc-031-developmental-value`, descended from preserved FKC-030 commit `6a5749618cb8ecfd3dc8dca50659f804f84a9aa3`.

## Layout

- `registry/` — prospectively committed protocol registrations (`E1_CAUSAL_DEVELOPMENTAL_VALUE.json`, `E2_ORGANIZATION_AND_OVERHEAD.json`, `E3_PREDICTORS_AND_RECURSIVE_DEPTH.json`, `REGISTRATION_SHA256SUMS`). Do not alter after execution.
- `sk_core.py` — pure `{S, K}` normal-order reduction engine with exact hard `max_allocs` enforcement, separate `prim_steps` (`K`/`S`, including `D_0`/`D_1`) vs derived `macro_steps` (`eid >= 2`), execution-only compilation (redundant `canon_rules` removed), and Theorem `T1` excess-leaf verification.
- `sk_learner.py` — cold-start learner, exact hard-cap budget enforcement (`budget_used <= target`), class-level admission interventions, Window-1 counterfactual knockout engine (`hard_ban` and `soft_drop`), lazy reuse-triggered execution-only compilation (`R = 2`), Stage-2 frozen transfer probes, wall-clock benchmark, and complete diagnostics (`D1`–`D4`).
- `run.py` — executes `T1`, `E1`, `E2`, `E2b`, `E3`, and `D1`–`D4` deterministically, recording both registration and frozen implementation commit/file hashes, and packages `run.zip`, `summary.json`, and `SHA256SUMS`.
- `verify.py` — verifier checking `SHA256SUMS`, `REGISTRATION_SHA256SUMS`, strict hard-cap budgets (`<= target`), `U_hard` exclusion from `RawSK_{<=7}`, proof DAG replay from `{K, S}`, Theorem `T1` exhaustiveness, all `summary.json` fields, all 11 verdicts (`H1a`–`H3c`), and optional `--replay`.

## Boundaries

- `FKC-001` through `FKC-030` remain strictly untouched.
- Zero external domain knowledge, target combinators, or evaluator inventories enter any autonomous learner (`TOP10_HUBS` selection in `E1` is an offline `EVALUATOR_ONLY` counterfactual audit intervention).
- Both registrations and implementation are frozen in Git before confirmatory execution.
- Non-gradient CPU symbolic research only.
