# FKC-032 phase guide

FKC-032 investigates **Functional Organization and Cumulative Intellectual Development** in pure `{S, K}` combinatory logic on branch `research/protomind-fkc-032-functional-organization`, descended from preserved FKC-031 commit `c60d163ba121fb2838e3ffb04beeffc998611869`.

## Layout

- `registry/` — prospectively committed protocol registrations (`E1_FUNCTIONAL_CLASSES_AND_LINEAGES.json`, `E2_INFORMATIVE_CUMULATIVE_TRANSFER.json`, `E3_BOUNDED_RETENTION_AND_ORGANIZATION.json`, `REGISTRATION_SHA256SUMS`). Locked in Git before implementing or running any FKC-032 code.
- `sk_core.py` — pure `{S, K}` normal-order reduction engine with strict pre-increment `max_allocs`, separate `prim_steps` (`K`/`S` incl. `D_0`/`D_1`) vs derived `macro_steps` (`eid >= 2`), de Bruijn level canonical representation, intrinsic `EVALUATOR_ONLY` 4-axis structural flags (`drops`, `dups`, `reorders`, `right_nested`), and Theorem `T2` verification.
- `sk_learner.py` — cold-start learner, exact hard-cap budget stopping (`0` overshoot), `E1` structural-class causal ablations & W1-observable lineage subtree knockouts (node-only, subtree, `prim_leaves`-histogram-matched random), `E2` unbiased uniform frozen transfer probes (`s=10`, `s=11`, full-bank, `pl=9` matched) with 4-stage utilization funnel and 3-way informativeness gate (`SUPPORTED` / `NOT_SUPPORTED` / `UNINFORMATIVE`), `E3` bounded working-bank retention/replacement (`K_cap = 2,000`, honest active + tombstone retention accounting, `O(1)` dead-row/col skip), and diagnostics `D1`–`D4`.
- `run.py` — deterministic runner producing `run.zip` (`e1.json`, `e2.json`, `e3.json`), `summary.json`, and `SHA256SUMS` with Git HEAD and code/registry SHA-256 provenance.
- `verify.py` — independent verifier checking `SHA256SUMS`, `REGISTRATION_SHA256SUMS`, code cleanliness & hashes (`--allow-dirty` only for dev smoke checks), strict hard-cap budgets, `U_hard` exclusion from `RawSK_{<=7}`, proof DAG replay from `{K, S}`, Theorem `T2`, `E2` informativeness gates, `E3` bounded-bank invariants, all `summary.json` fields, all 10 verdicts (`H1a`–`H3c`), and optional `--replay`.

## Boundaries

- `FKC-001` through `FKC-031` remain strictly untouched (all frozen FKC-030 and FKC-031 verdicts preserved).
- Zero external domain knowledge, desired functional categories, target combinators, or evaluator inventories enter any autonomous learner in `E2` or `E3`. `E1` structural-class ablations and lineage knockouts are explicitly classified as `EVALUATOR_ONLY` offline/intervention causal experiments.
- Non-gradient CPU symbolic research only; pure `{S, K}` foundation (no heterogeneous knowledge fusion).
