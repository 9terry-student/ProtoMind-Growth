# FKC-031 independent blind review record

- **Reviewer agent:** `fkc031-blind-review` (read-only blind Reviewer, task `task_agent_mxedyc65_2`)
- **Completed:** `2026-12-08 16:49 KST`
- **Branch / registration commit / frozen code commit:** `research/protomind-fkc-031-developmental-value` / `d9f2fdc155300846da597dfab3d9bbd43eb8db27` / `b971213f41505532e39fbf607283b77ee262d4ff`
- **Archive hashes verified:**
  - `e50e96a3dc5b8cab52e6a15ee74ab08d6a7a1a13a67db7a0e4f64bf848294bd7  run.zip` (`76,249` bytes)
  - `51a4d6153ddcca7cc61627b1f3c3f3730dd8b969f8b3f6b967b4e435ad021c30  summary.json` (`9,015` bytes)
- **Verdict:** **PASS_WITH_DISCLOSURES (`0` P0, `0` P1, `2` P2 interpretive disclosures, `9` P3 minor notes)**

## Independent verdict recomputation (`11/11` exact match vs `summary.json`)

| Hypothesis | Verdict | Key numbers | Margin / status |
| --- | --- | --- | --- |
| `H1a` | **SUPPORTED** | drops LIT `[27,24,25,26,27]`, EXEC `[31,29,29,29,33]`; med rel drop `0.862` / `0.879` | Robust |
| `H1b` | **NOT_SUPPORTED** | LIT drops `[6,5,6,7,6]`; EXEC drops `[-3,-4,-3,-4,-2]` | Invariant across metric definitions |
| `H1c` | **NOT_SUPPORTED** | excess `[-6,5,8,7,1]` | Robust |
| `H1d` | **SUPPORTED** | `79/86 = 0.919` | Inflated — see **P2-2** (`6/13 = 0.4615` direct) |
| `H2a` | **SUPPORTED** | gains `[3,2,2,1,3]`, med `2` (threshold `>= 2`) | At exact threshold |
| `H2b` | **SUPPORTED** | retention savings `0.706–0.714`; lazy med `33 >= 31` | Robust |
| `H2c` | **NOT_SUPPORTED** | `1/5` wins; med `19` vs LIT `22` | Robust |
| `H2d` | **NOT_SUPPORTED** | `0/5` wins; med `20` vs LIT `22` | Robust |
| `H3a` | **SUPPORTED** | `rho = 0.913` vs `|rho_dl| = 0.291`, `n = 94` | Robust, narrow cohort |
| `H3b` | **NOT_SUPPORTED** | `VALUE` `[14,14,13,13,14]` vs `SHUFFLED` `[26,31,21,24,24]` | Robust |
| `H3c` | **NOT_SUPPORTED** | ratio `1.0`, gain `0` in `5/5` seeds | Unpowered — see **P2-1** |

## Disclosed P2 findings (interpretive limitations; code matches registry)

1. **P2-1: `H3c` could not detect an effect (frontier masking).** `FROZEN_W6_FULL` and `FROZEN_W6_EARLY_ONLY` produced identical outputs on `5/5` seeds: identical `attempts` (`2,082 / 14,623 / 3,975 / 15,486 / 15,250`), identical `39,596` skipped pairs, identical `sched_ops`, identical `new_proper_beyond_sk7` (`[54, 100, 42, 128, 101]`), and `late_parent_fraction = 0.0` in every seed. Because `EXEC_PRIMSIZE` has `min_incomplete_sum = 9` at W3 and `10` at W6, W2–W6 entries share the same `prim_leaves` buckets; the probe scheduler (`sk_learner.py:1086-1090`) scans each bucket in `eid` order and exhausts `300,000` allocs at sum `10` before reaching any W4–W6 entry. The implementation strictly matches the registry, so `NOT_SUPPORTED` stands as the frozen verdict, **but must not be reported as evidence against Stage-2 causal transfer.**
2. **P2-2: `H1d` pooled recovery (`0.919`) overstates route-around via alternative paths.** `hard_ban` blocks only the hub's own ID (`sk_learner.py:619, 1068`), leaving the hub's already-admitted Window-1 descendants usable. Rebuilding ancestry from the exported proof DAG showed that **`73 / 86`** pooled attributed late `U_hard` descendants were constructed in the baseline without using the hub as a direct parent anywhere in Windows 2–6; all `73/73` were recovered. Rerunning all 10 seed-`31121` knockouts scoring only the **`13`** descendants that truly depend on the hub during Windows 2–6 recovered **`6 / 13 = 0.4615`** — still clearing the `0.25` threshold, on `n = 13`.

## Disclosed P3 findings (9 minor notes)

1. **`H2a` at exact threshold:** median paired gain is exactly `+2` (`run.py:159`), and one seed gains `+1`.
2. **`H1b` wording ambiguity (verdict invariant):** `"compact U_hard"` is evaluated via `u_hard`, crediting `2` filtered `dl = 11` hits per seed (`sk_learner.py:693`). Under `admitted_u_hard` or `u_hard_dl_le10`, `LITERAL` passes (`[8,7,8,9,8]`, med rel drop `0.276`), while `EXEC` still fails (`[-1,-2,-1,-2,-1]`).
3. **Filter target exclusions:** `FILTER_DL_CAP10` excludes all `107/350` `U_hard` targets with `dl = 11` (arity 4) from the pairing bank. `FILTER_RELEVANT_ONLY` excludes `0` (`filtered_u_hard = 0` in all `10` runs).
4. **`H1c` control quality:** controls are selected by outcome (`late_u_hard_desc == 0`) and matched only on `prim_leaves` and `eid`, making them much less productive overall (seed `31121`: `22,546` total late descendants for hubs vs `4,996` for controls). Because banned pairs cost `0` allocs, knockouts can raise `U_hard` (hub KO `+6` and `+4`; ctrl KO `+5` in seed `31193`).
5. **`H3a` narrow cohort:** `n = 94` of `4,270` W1–W3 entries, all from Window 1 (`eid 2..95`). Independent `scipy` computation reproduces both Spearman `rho` values to 6 decimal places.
6. **Novelty arms cold-start key:** entries admitted from Window 2 onward start with key `2 * prim_leaves` (`sk_learner.py:802`, unregistered detail). Identical across `VALUE` and `SHUFFLED`; W1 states match on `5/5` seeds; shared scheduler RNG (`L580`) and separate shuffle RNG (`L576`).
7. **`LAZY` window-stop edge:** when a lazy compile triggers a window stop, the already-popped pair is skipped (`sk_learner.py:626-631`). Across all `10` `LAZY` runs: `4,368` compiles each, `0` compile failures.
8. **`E2b` timing nuances:** cyclic rotation `idx % 4` over `5` seeds repeats one order (`sk_learner.py:1419`); deadline polling occurs every `16` iterations for learners (`L610`) and every `32` attempts for `PRIM_BFS` (`L1372`); longest run was `2.0864 s`; CPU time ≈ wall time throughout; wall-clock timings are inherently non-replayable.
9. **Verifier & ledger minor gaps:** `verify.py` does not check `code_or_registry_dirty` or `code_sha256` (verified manually by reviewer); `PRIM_BFS` ledger omits `sched_ops`.

## Independent checks that passed

- **Hashes & provenance:** `run.zip` and `summary.json` match `SHA256SUMS`; registries match `REGISTRATION_SHA256SUMS` and `e1.json`, unchanged between `d9f2fdc` and `b971213`. `git_head = b971213`, `code_or_registry_dirty = false`, all 4 code hashes match working tree and HEAD.
- **Prior phases untouched:** `git diff 6a57496..HEAD` touches only `fkc031/`.
- **Theorem `T1`:** `626` pure `{S}` trees (`n = 1..8`), `541` normalized, `0` violations, minimum excess equals `n` at every level; leaf counts `1–6` have `0` abstains; only `S` (`U_ext`) and `S S` (`U5_a4`) hit panels (`U_hard = 0`). All-$n$ statement is a monotonicity argument sketch, not a machine-checked proof.
- **Strict pre-increment alloc cap:** verified at `sk_core.py:185–411` and tested empirically across all `20,134` raw trees at caps `{1200, 300, 60, 17}` (max `eval + canon == cap`, zero overshoot).
- **Strict hard-cap budgets:** across all `402` windows, `0` overshoot, slack `<= 1,199 < 1,200`. Knockouts `1,798,803–1,799,993`; frozen probes `298,807–299,701`. Exact ledger identity `eval + canon + compile == exec` holds everywhere.
- **Panels & `RawSK_{<=7}` abstains:** independent enumeration reproduced identical `U_core = 267`, `U_ext = 375`, `U5_a4 = 5,639`, overlap `25`, `U_hard = 350`. Loosened-limit rerun of the `82` abstains normalized `73/82` with `0` in `U_hard`.
- **E1 snapshot fidelity:** rerun of `EXEC` seed `31121` matched stored windows and `U_hard` keys; empty-ban resume from W1 snapshot reproduced baseline identically (`seen`, `tried`, `U_hard`, `1,799,374` allocs); `hard_ban` keeps hub key in `seen`; `soft_drop` re-admits as `eid 4358`; banned ID never appears as a parent in either regime.
- **`D3` and `D2`:** `dag_depth`, `cw_chain_depth`, `dag_size`, `u_hard_chain_depth`, and `u_hard_parent_count` recomputed from both exported proof DAGs with `0` mismatches. `D2` has `0` empty cells (`4 × 50`).
- **Information boundaries:** panel lookups write only metrics/flags (`sk_learner.py:476–491, 687, 695, 715–717`); scheduling keys depend strictly on `prim_leaves`, `dl`, `eid`, or past `novelty` yield; `CLASSIC_COMBINATORS` is used solely in `D4` (`L1692`).

## Open items noted by reviewer

- `geom_cw_chain_depth` and `beyond_sk7_chain_depth` cannot be independently recomputed from the exported proof DAG alone (audited via code inspection only).
- Single-run execution cannot be proven solely from repository artifacts.
- `fkc031/results/` and documentation files remain untracked locally pending explicit user preservation instruction.
