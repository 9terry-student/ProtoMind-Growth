# FKC-039 Official Confirmatory Results — Continued Endogenous Knowledge Expansion

* **Phase:** FKC-039 — Continued Endogenous Knowledge Expansion (`protomind_core` v1.3.0)
* **Branch:** `research/protomind-fkc-039-continued-endogenous`
* **Parent Phase:** FKC-038 (`3235e7079b00d3d09bc07f1f13456dfc8ab0447f`, untouched; `fkc001/`–`fkc038/` and `protomind_core/sk_engine.py` untouched)
* **Prospective Registration Commit:** `57d98c2c3f7279a177ae740ac6f231592ed03aa7` (locked prior to all Core v1.3.0 code edits)
* **Initial Frozen Code Commit (Attempt 1 — CANCELLED):** `f26af9c41b172eb906528ec9c2eb647c69166e77` (full run `--scale 1.0` cancelled after `3,355 s` / `55m 55s`, exit `137`, during E4 due to `O(M^3)` `lossless_backward_subsumption` bottleneck; exploratory only, partial outputs not archived)
* **Re-Frozen Code Commit (Official Attempt 2):** `826c0bff27aea7bc0b456d1137162bf0dac13636` (`code_or_registry_dirty: false`; semantics-preserving reverse-dependency max-heap optimization of `lossless_backward_subsumption` + E4 per-seed print logging)
* **Confirmatory Run:** `--scale 1.0`, `CPU_ONLY_ZERO_GRADIENT`, `2,398.03 s` wall clock (`E1 34.57 s`, `E2 218.65 s`, `E3 211.30 s`, `E4 1,930.61 s`), Python `3.13.2` (`Windows-11-10.0.26300-SP0`)
* **Confirmatory Seeds (prime, `n = 7`):** `[39019, 39023, 39041, 39043, 39047, 39079, 39089]` (pilot seed `38993` strictly excluded; candidate `39007` unused; verified `0` occurrences as keys/values in all result JSONs — the only two `"38993"` substrings in `e4.json` are `exec_allocs` integers `3899304` and `3899367`)
* **Independent Standalone Verifier (`fkc039.verify`):** **`PASS (0 errors)`** (`221.7 s`)
* **Independent Blind Review (`fkc039-blind-review`):** **`PASS_WITH_DISCLOSURES`** (`0 CRITICAL`, `0 MAJOR`, `5 MINOR`, `10 DISCLOSURE`; `90/90` checks and `11/11` verdicts exact match)
* **Official Tally:** **`10 SUPPORTED / 1 NOT_SUPPORTED`** (`11` preregistered hypotheses, `90` total criteria; zero post-hoc threshold edits)
* **Retroactive Verdict Notice:** Resolving FKC-038 `D1` (`max_depth = 512` + iterative `whnf`) is strictly diagnostic and forward-looking; **FKC-038's official `H3a = NOT_SUPPORTED (16/17)` verdict remains permanently frozen and untouched.**

---

## 1. Official Verdict Table (11 Preregistered Hypotheses, 90 Checks)

All one-sided Wilcoxon signed-rank `p`-values are exact enumerations over `2^7 = 128` sign assignments (independently recomputed with `fractions.Fraction`).

| ID | Study | Verdict | Checks | Primary Quantitative Evidence (Median `[min..max]`, exact `p`) |
|---|---|---|---:|---|
| **H1a** | E1 | **SUPPORTED** | 12 / 12 | `0` `fkc*` imports in core; `verifier.py` stdlib-only (`enum`, `json`); PEP 562 lazy import OK; engine equiv `0` mismatches (`20,134` trees + `750` `u_ext` + `500` derived); `32/32` controls exact (`4/18/3/5/2`); `m7` round-trip `0` failures; `m-A` delta probe exact (`0/0` normal, `137/11` injected); `D2` batch verifier ops itemized (`9` calls / `63` steps / `1,561` ops) |
| **H1b** | E1 | **SUPPORTED** | 14 / 14 | FKC-038 archive intact (`980e58bf…`): `9,742` DAG nodes, `2,332` E2 + `6,310` E3 laws (`0` K/S viol.), `4,713` E4 traces; FKC-037 archive intact (`aef5fcd4…`): `10,573` DAG / `3,082` laws / `734` traces; FKC-036 archive intact (`e4c76e6b…`): `588` IPC lemmas — `0` not-proved |
| **H2a** | E2 | **SUPPORTED** | 11 / 11 | Measured `sk_eval_allocs = 0` and `sk_unique_evals_delta = 0` in all modes; exact Tier 1 SHA-256 parity `PERSISTENT_PROPAGATED == FULL_REBUILD` on all `56/56` snapshots (`SURV` + `UNIF`); `0` bad across `5,337` universal laws (`0` K/S viol.), direct mult-table eqs, and ground samples; P16 ground-sub `dag_err = 0`, `0` refuted (`1,078 P / 42 U`); `PersistentEndoState` JSON round-trip `4/4` snapshot SHAs exact (`seed = 39019`) |
| **H2b** | E2 | **NOT_SUPPORTED** | 4 / 5 | `SURV` cumulative `FULL − PERS` saved `403,262` `db_ops` (`p = 1/128`), `3.0577 s` wall (`p = 1/128`), `wall_saved_ratio = 0.5200 [0.4297..0.6099]` (`7/7 >= 0.25`, pre-serialization), and `PERS/FULL` P16 law count `1.2372× [1.1538..1.3395]` (`>= 0.85`), **but** `surv_db_ops_saved_ratio_ge_0_30` held in only **`2/7` seeds** (`0.2936 [0.2100..0.3206]`) vs required `7/7` |
| **H2c** | E2 | **SUPPORTED** | 4 / 4 | Retroactive propagation on old collisions (`SURV`): cumulative `P8+P12+P16` `2,363 [1,721..2,797]` (`7/7 >= 500`); fixed-tool `P12→P16` `602 [388..777]` (`7/7 >= 50`); P16 active Tier 1 `PERS − NAIVE = +342 [298..401]` (`7/7 >= 100`, `p = 1/128`) |
| **H3a** | E3a | **SUPPORTED** | 8 / 8 | `K2` extraction at measured `sk_eval_allocs = 0`, `unique_evals_delta = 0`: `SURV` `469 [427..621]` new minimal laws (`7/7 >= 30`; `3,385` `SURV` + `416` `UNIF` = `3,801` total); `0` not-proved, `0` K/S viol.; deductive `crit_pair` `0` `REFUTED` (`3,577 P / 37 U` `SURV`, `434 P / 0 U` `UNIF`); ground-sub `dag_err = 0`, `0` refuted (`524 P / 36 U`) |
| **H3b** | E3a | **SUPPORTED** | 4 / 4 | `SURV` multi-variable minimal laws rose from `8 [7..9]` (base) to `57 [19..58]` (combined), paired gain `+49 [12..49]` (`7/7 >= 5`, `p = 1/128`); `SURV − UNIF` enriched multi-var `+56 [19..58]` (`7/7 > 0`, `p = 1/128`; `UNIF` dropped `3 → 0`, gain `-2 [-4..-1]`) |
| **H3c** | E3a | **SUPPORTED** | 3 / 3 | Deductive explanation of `300` sampled `SURV` Tier 1 eqs/seed: `R_T2a = 95`, `R_T2ab = 99`, `R_T2ab_K2 = 102`; paired `R_T2ab_K2 − R_T2a = +9 [6..14]` (`7/7 > 0`, `p = 1/128`; incremental `R_T2ab_K2 − R_T2ab = +3 [0..6]`, `p = 1/64`); `2,898/2,898` explanation proofs (`5,796` traces) `PROVED` |
| **H3d** | E3b | **SUPPORTED** | 10 / 10 | Online `INCR_ENDO_LAW_FB` at `theory_allocs = 0` saved `524 [465..581]` evals (`7/7 >= 100`); `FULL − INCR` saved `154,232` theory `db_ops` (`7/7`, `p = 1/128`) and `0.9286 s` theory wall (`7/7`, `p = 1/128`); `BATCH` verifier `db_ops` all positive (`49,265 [45,777..54,321]`); `8,720/8,720` traces `PROVED` & bank-NF matched (`0` K/S viol.); max budget gap `966 <= 2,400` |
| **H4a** | E4 | **SUPPORTED** | 17 / 17 | `3/3` checkpoint parity byte-exact (`seed = 39019`); `0` DAG/cycle errors; max per-seed alloc spread `1,164 <= 2,400`; `13,966` P64 endo laws + `81,033` P64 `K2` laws `PROVED` (`0` K/S viol.); P64 ground-sub `dag_ref/inv/unr = 0/0/0`, `0` refuted (`543 P / 17 U`\*); `FIXED36` `P64−P32 beyond_SK7 = +6,732` (`p = 1/128`); Jaccard vs `NO_REUSE_H21 = 0.0263`; vs `UNIF u_hard = +26` (`p = 1/128`); vs `NO_REUSE = +22` (`p = 1/128`) |
| **H4b** | E4 | **SUPPORTED** | 2 / 2 | `FIXED36_H9_SURV` `P64 − P32` `u_hard = +10 [3..14]` (`49 → 57`, `7/7 >= 3`, `p = 1/128`). **Caveat:** baseline arms also increased over P32→P64 (`NO_REUSE +9 [8..14]`, `UNIF +5 [5..9]`), so continued `u_hard` growth is not specific to `SURVIVAL_RETAIN` (see §6.1 & `REVIEW_RECORD.md` `D39-6`) |

\*See `REVIEW_RECORD.md` `m39-B`: `E4_EXTENDED_64P_EXPANSION.json:64` narrative wording says 0 ground-sub samples remain `UNRESOLVED`, whereas the executable registered criteria (`:74-75`) check `dag_refuted_or_invalid == 0`, `dag_unresolved == 0`, and `ground_sub_refuted == 0`. `17/560` P64 ground-sub samples are `UNRESOLVED` (`0` refuted). Official verdict follows the registered criteria.

---

## 2. Provenance & Achievement-Level Classification

Note: provenance is tracked in registries, docstrings, and documentation rather than as a per-record tag inside `run.zip` (`REVIEW_RECORD.md` `D39-9`).

| Component | Provenance Tag | Achievement Level |
|---|---|---|
| Pure `{S, K}` combinator engine (`sk_engine.py`, frozen unchanged from FKC-038), iterative-`whnf` de Bruijn verifier (`verifier.py`), demand-driven budgets | `HUMAN_SPECIFIED_PRIOR` | Fixed initial algebraic & formal-verification primitives |
| Survival policy updater, tool promotion heuristic, `PersistentEndoState` incremental propagator, Tier 1→2 abstraction operators (`shared_abs`, `erase_abs`, `plotkin_lgg`, `iter_lift`), Tier 2→`K2` operators (`crit_pair`, `erase_lift`, `law_lgg`), reverse-dependency max-heap `lossless_backward_subsumption` | `HUMAN_SPECIFIED_PRIOR` | Fixed domain-general operators (zero external math theorems, zero target inventories, zero training problems) |
| Experimental registries (`E1..E4*.json`), runner, standalone verifier, blind audit harness (`fkc039/*`) | `EXTERNAL_RESEARCH_AGENT` | Prospective experimental methodology & independent verification |
| Reference panels (`raw_sk_7`, `u_core`, `u_ext`, `u_hard`, `u5_a3`), classic combinator label lookup (`CLASSIC_REF_MAP`), HM typability | `EVALUATOR_ONLY` | Strictly post-hoc reporting; zero import or access from `protomind_core` |
| Survival policy tables, promoted tool DAGs (`L0..L67`), collision-derived Tier 1 ground eqs, verified Tier 2a/2b universal laws, verified `K2` law-from-law rules, deductive explanation proofs, online rewrite traces | `PROTOMIND_CORE_GENERATED` | Parameter learning + autonomous synthesis of verified pure-`{S,K}` functions, laws, and second-order equational consequences from own experience (NOT autonomous modification of learning rules) |

---

## 3. Study E1 — Core v1.3.0 Remediation (`m-A`–`m-C`, `D1`, `D2`) & Re-Audit

1. **`m-A` (Mechanical `sk_eval_allocs` counter):** Replaced literal `0` with before/after counter deltas (`sk_eval_allocs`, `sk_unique_evals_delta`). E1 probe verified `0 / 0` during normal extraction and exact detection of injected `137` allocs / `11` unique evals (`passed = true`). (See `m39-E` for the `_debug_hook` limitation; blind reviewer's live instrumentation confirmed `0` `eval_demand` calls across all `196` extraction/update/`K2` calls out of `462,812` total `eval_demand` calls.)
2. **`m-B` (Standalone `fkc039/verify.py`):** Removed all imports of `fkc039.run` (static and dynamic) and inlined standalone verdict computation for all `90` checks (`PASS, 0 errors`, `221.7 s`). (See `m39-C` for fields left to archive checks in `verify.py`, all of which were exhaustively re-verified by the blind reviewer.)
3. **`m-C` (Opaque `VerifyCache` & `lemma_db` boundary):** Replaced raw caller dict `_law_cache`/`_weak_cache` parameters with an opaque `VerifyCache` object (rejecting raw dicts and subclasses with `invalid_cache_object`), validated full `lemma_db` closedness independently of cache hits (`open_lemma_in_env`), and returned `INVALID_EVIDENCE("malformed_lemma_db_entry")` for JSON-list entries. (See `m39-A`: in CPython, direct mutation/closure inspection of a genuine `VerifyCache` instance can still poison it in-process, so it should be described as an **encapsulated non-dict cache handle**, not cryptographically tamper-resistant.)
4. **`D1` (Iterative `whnf` & `max_depth = 512`):** Rewrote `whnf` iteratively (resolving long left-spine recursion up to `n = 1000/3000`; `shift`/`subst` remain recursive and fail closed on deeply nested arguments, `D39-8`) and forwarded `max_depth` (`512` default) across `db_normalize`, `verify_sk_dag_nodes`, and `verify_open_equiv_db`. **Diagnostic on FKC-038 `CONT68_H9_SURV` `seed = 38039`:** at `max_depth = 96`, `218` proved and `[[4421, "normalize_db_depth"], [8394, "unresolved_parent"]]`; at `max_depth = 512`, **`220/220` proved, `0` unresolved/refuted/invalid**. FKC-038's official `H3a = NOT_SUPPORTED` remains frozen.
5. **`D2` (Itemized batch verifier ops & state bytes):** Added verifier `calls`, `db_steps`, `db_ops`, stage wall times, and JSON representation bytes to batch `discover_laws` (`d2_probe`: `13,669` `theory_allocs`, `9` calls, `63` steps, `1,561` ops, `0.0255 s`, `1,367 B`, `passed = true`) and `persistent_state_json_bytes` / `state_serialize_wall_sec` to `PersistentEndoState`. (Residual accounting nuances logged as `m39-D`.)
6. **32-control battery (`32/32` exact):** `4` `semantic_refuted`, `18` `invalid_evidence` (adding `cache_hit_with_unused_open_lemma_mc`, `json_list_lemma_db_entry_mc`, `poisoned_raw_dict_cache_rejected_mc`), `3` `valid_soundness` (adding `deep_dag_node_resolved_high_max_depth_d1`), `5` `divergence_boundary` (adding `deep_dag_node_low_max_depth_d1`, `open_equiv_low_max_depth_d1`), `2` `diverging_context_rewrites`.
7. **Prior-archive re-audit (`H1b`, `0` not-proved):**
   * FKC-038 `run.zip` (`980e58bf…efd8`): `9,742` DAG nodes, `2,332` E2 P16 laws + `6,310` E3 P32 laws (`0` K/S viol.), `4,713` E4 online traces.
   * FKC-037 `run.zip` (`aef5fcd4…ae2c`): `10,573` DAG nodes, `3,082` E3 laws, `734` E4 traces.
   * FKC-036 `run.zip` (`e4c76e6b…a54d`): `588/588` IPC lemmas.

### 3.1 Semantics-Preserving Optimization & Re-Freeze (`f26af9c → 826c0bf`)

Attempt 1 (`f26af9c`) ran `3,355 s` (`55m 55s`) at `--scale 1.0` before cancellation (exit `137`) during E4. Profiling on excluded pilot seed `38993` traced the bottleneck to `lossless_backward_subsumption` in `protomind_core/core.py` (an `O(M^3)` re-scan over candidate rule sets reaching thousands of laws at P32–P64). Commit `826c0bf` (`+70 / -15` lines across `protomind_core/core.py` and `fkc039/run.py`) replaced the inner loop with an exact reverse-dependency max-heap (including an `n == 0` base-case guard for single-rule identity inputs) and added E4 per-seed progress prints:

* **Pilot speedup (`seed = 38993`):** `K2@P32` prune `46.14 s → 1.03 s` (`44.7×`); `ps.update@P48` prune `9.42 s → 0.08 s` (`112.9×`).
* **Equivalence verification:** Lead checked 500 random/edge cases + 2 real P16 hook calls (`0` mismatches) and compared `--scale 0.08` smoke outputs (`e1`, `e2`, `e3`, `verdicts` byte-identical; `e4` differed only in serialized `checkpoint_sizes_kb` by `0.01 KB` from `wall_sec` digit width). The blind reviewer completed a hand proof plus fuzzing against the exact `f26af9c` blob across `30,000` random cases + `3,000` large cases (`148,559` rules total) + `275` real E2/E3 calls (`n <= 771`): **`0` mismatches**. (E4 raw sizes up to ~`11k` rules were covered by the hand proof, not brute-force fuzzed.)
* **Wall-clock sensitivity:** Non-clock fields are provably identical between `f26af9c` and `826c0bf`. Reviewer counterfactual estimates at the old subsumption cost keep `H2b` wall saving at `0.225–0.362` (`6/7 >= 0.25`, while `H2b` still fails on `db_ops`) and `H3d` `FULL − INCR` theory wall at `p = 1/128`.

---

## 4. Study E2 — Continuous Incremental Persistent Extraction (P4/P8/P12/P16)

All three modes ran on identical P4/P8/P12/P16 bank snapshots (`1.2M exec_allocs` total per seed) with measured `sk_eval_allocs = 0` and `sk_unique_evals_delta = 0`. `PersistentEndoState` JSON reload parity after P4, P8, and P12 on `SURVIVAL_RETAIN` `seed = 39019` was **`4/4` exact** on both state SHA-256 (`p4: babfb1b2…`, `p8: 162b45c1…`, `p12: 176d99eb…`, `p16: aa18cc4d…`) and result SHA-256.

### 4.1 Cumulative Cost & P16 Output Comparison (Medians `[min..max]`, `n = 7`)

| Arm | Mode | Cum `calls` | Cum `db_ops` | `db_ops` Saved vs `FULL` | Cum `wall_sec` (pre-ser.) | `wall` Saved vs `FULL` | P16 Active Tier 1 | P16 Min Laws (`2a + 2b`) | P16 Repr / State KB |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `SURVIVAL_RETAIN` | `FULL_REBUILD` | 6,586 `[6,429..6,979]` | 1,410,441 `[1.34M..1.73M]` | — | 5.938 `[4.623..7.279]` | — | 9,365 `[8,944..10,382]` | 241 (`208+33`) | `80.9 KB` / `—` |
| `SURVIVAL_RETAIN` | `PERSISTENT_PROPAGATED` | **3,778** `[3,458..3,982]` | **970,032** `[0.96M..1.37M]` | **0.2936** `[0.2100..0.3206]` | **2.839** `[2.147..3.387]` | **0.5200** `[0.4297..0.6099]` | **9,365** (`56/56` SHA eq.) | 293 (`257+37`)\* | `98.5 KB` / **`6,727.8 KB`** |
| `SURVIVAL_RETAIN` | `NAIVE_NEW_ONLY` | 3,147 `[2,988..3,234]` | 840,480 `[0.75M..1.28M]` | 0.404 (obs.) | 2.267 `[1.781..2.814]` | 0.618 (obs.) | 9,008 `[8,611..9,981]` | 254 (`223+26`) | — |
| `UNIFORM` | `FULL_REBUILD` | 4,466 `[4,292..4,880]` | 1,202,490 `[1.11M..3.67M]` | — | 3.941 `[2.828..4.273]` | — | 5,178 `[4,520..5,764]` | 104 (`94+8`) | `34.7 KB` / `—` |
| `UNIFORM` | `PERSISTENT_PROPAGATED` | 2,618 `[2,380..2,754]` | 937,740 `[0.86M..2.92M]` | 0.2157 `[0.1531..0.2549]` | 1.352 `[1.187..3.038]` | 0.6621 `[-0.0743..0.7196]` | 5,178 (exact parity) | 130 (`121+9`)\* | `44.0 KB` / `3,398.5 KB` |
| `UNIFORM` | `NAIVE_NEW_ONLY` | 2,297 `[2,120..2,401]` | 969,114 `[0.80M..1.97M]` | 0.194 (obs.) | 1.296 `[1.158..2.427]` | 0.671 (obs.) | 4,969 `[4,335..5,542]` | 104 (`99+7`) | — |

\*`PERSISTENT_PROPAGATED` retains conjecture support accumulated from earlier, subsequently superseded equations, producing **`1.2372× [1.1538..1.3395]`** (`SURV`) / **`1.2346× [1.1579..1.3333]`** (`UNIF`) as many minimal laws as `FULL_REBUILD` (e.g., on `SURV` `seed = 39019` P16, `+38` laws `FULL` lacks and `-2` laws `FULL` has; all `100%` `PROVED`). Consequently, `H2b`'s `>= 0.85 × FULL` count check passes trivially, whereas a fresh one-shot rebuild matches `FULL` exactly (`D39-2`).

### 4.2 Snapshot Scaling (`SURVIVAL_RETAIN`, Medians)

| Snapshot | `FULL` `calls` / `db_ops` / `wall` | `PERS` `calls` / `db_ops` / `wall` | `NAIVE` `calls` / `db_ops` / `wall` | Active Tier 1 (`FULL=PERS` vs `NAIVE`) |
|---|---|---|---|---|
| **P4** | `856` / `183,441` / `0.562 s` | `856` / `183,977` / `0.571 s` | `856` / `183,977` / `0.571 s` | `1,756` vs `1,756` |
| **P8** | `1,374` / `321,232` / `1.286 s` | `1,003` / `287,607` / `0.847 s` | `747` / `203,362` / `0.461 s` | `4,015` vs `3,917` |
| **P12** | `1,884` / `384,617` / `1.799 s` | `889` / `245,913` / `0.576 s` | `700` / `204,687` / `0.423 s` | `6,696` vs `6,459` |
| **P16** | `2,500` / `485,052` / `2.231 s` | `985` / `254,542` / `0.932 s` | `800` / `209,184` / `0.515 s` | `9,365` vs `9,008` |

### 4.3 Why `H2b` Failed (`NOT_SUPPORTED`, 4/5) & Full State-Serialization Cost

* **`db_ops_saved_ratio` across the 7 `SURVIVAL_RETAIN` seeds:** `[0.3177, 0.2100, 0.3206, 0.2845, 0.2963, 0.2936, 0.2861]`. Five of seven seeds fell just below the locked `0.30` threshold (`2/7` met vs required `7/7`), even though `PERS` cut verifier `calls` by `~42.6%` (`6,586 → 3,778`) and beat `FULL` on every seed (`+403,262 [364,345..471,549]` `db_ops`, `p = 1/128`). Reason: cached/skipped conjectures are predominantly low-`db_ops` checks, while newly formed conjectures at later periods (plus retained superseded-support candidates) carry higher average `db_ops`/call, and `P4` pays identical cold-start `db_ops` (`183.4k`).
* **Memory & serialization trade-off (`m39-D`, `D39-1`):** `PERS` `total_wall_sec` excludes `state_serialize_wall_sec`, which adds `0.925 s [0.440..1.110]` at P16 alone (`1.5–3.0 s` cumulative per `SURV` seed when serialized every snapshot). If serialization is included in `PERS` cumulative wall time, `wall_saved_ratio` drops to `0.080–0.268` (`2/7 >= 0.25`). Persistent JSON state is `6.41–7.72 MB` (`SURV` P16, median `6.73 MB` / `6,889,273 B`) vs `75–87 KB` (`80.9 KB` med) for `FULL`'s exported law list alone.
* **Retroactive propagation (`H2c`, `SUPPORTED` 4/4):** Under `SURVIVAL_RETAIN`, `2,363 [1,721..2,797]` old-only collisions became newly active/re-expressed across `P8+P12+P16` (including `602 [388..777]` during the **fixed-tool** `P12→P16` window, driven by shorter canonical witnesses entering existing equivalence classes). Leaving them unprocessed (`NAIVE_NEW_ONLY`) yields a net active Tier 1 deficit of `342 [298..401]` at P16 (`p = 1/128`); note `NAIVE` also retains stale superseded equations at `P8+`, so the true set of missed active equations is at least `342` (`D39-2`). Under `UNIFORM`, cumulative retroactive count is `1,080`, fixed-tool `P12→P16` is `221`, and P16 `PERS − NAIVE = +190 [154..222]` (`p = 1/128`).
* **P16 ground-sub audits (`1,120` samples total):** `SURV` `FULL` `265 P / 0 R / 15 U`, `PERS` `274 P / 0 R / 6 U`; `UNIF` `FULL` `271 P / 0 R / 9 U`, `PERS` `268 P / 0 R / 12 U` — all with `dag_refuted = dag_invalid = dag_unresolved = 0`.

---

## 5. Study E3 — Knowledge-from-Knowledge (`K2`) & Online Incremental Feedback

### 5.1 E3a Second-Order Law Derivation (`H3a`, `H3b`)

Three operators take previously verified Tier 2a/2b universal laws as input (`sk_eval_allocs = 0`, `sk_unique_evals_delta = 0`): deductive Knuth–Bendix overlap (`crit_pair`) and inductive generalization (`erase_lift`, `law_lgg`).

**Yield, Multi-Variable Decomposition & Cost (P16, Medians `[min..max]`, `n = 7`):**

| Arm | Base Min (`mv`) | `K2` New Min (`k2a + k2b`) | `K2` Uses `T2b` | `K2` New `mv` | Base `2a` Subsumed | Combined Min (`mv`) | `1-var` Frac (Base → Comb.) | `K2` `calls` / `db_ops` / `wall` / Repr KB |
|---|---:|---|---:|---:|---:|---|---|---|
| `SURVIVAL_RETAIN` | 241 (`8 [7..9]`) | **469** `[427..621]` (`371 + 98`) | 317 `[297..474]` | **49** `[12..49]` | 6 `[5..18]` | **712** (`57 [19..58]`) | `0.967 → 0.923` `[0.914..0.970]` | `1,066` / `1,367,080` / `1.045 s` / `149.2 KB` |
| `UNIFORM` | 104 (`3 [1..5]`) | 51 `[33..111]` (`42 + 9`) | 1 `[0..27]` | **0** `[0..0]` | 3 `[1..5]` | 149 (`0 [0..2]`) | `0.971 → 1.000` `[0.991..1.000]` | `291` / `49,750` / `0.186 s` / `16.3 KB` |

**7-Seed Operator Outcomes (Deductive vs Inductive Separation):**

| Arm | Operator | Kind | `PROVED` | `REFUTED` | `INVALID` | `UNRESOLVED` | Refutation Rate |
|---|---|---|---:|---:|---:|---:|---:|
| `SURVIVAL_RETAIN` | `crit_pair` | Deductive | **3,577** | **0** | 0 | 37 | **0.0%** |
| `SURVIVAL_RETAIN` | `erase_lift` | Inductive | 22 | **3,231** | 0 | 0 | **99.3%** |
| `SURVIVAL_RETAIN` | `law_lgg` | Inductive | 21 | **572** | 0 | 0 | **96.5%** |
| `UNIFORM` | `crit_pair` | Deductive | **434** | **0** | 0 | 0 | **0.0%** |
| `UNIFORM` | `erase_lift` | Inductive | 5 | **1,291** | 0 | 0 | **99.6%** |
| `UNIFORM` | `law_lgg` | Inductive | 0 | **368** | 0 | 0 | **100.0%** |

* **Mechanism × acquired-knowledge interaction (`D39-3`):** `K2` operators alone do **not** create multi-variable laws on `UNIFORM`'s law base (`k2_new_mv = 0` on `7/7` seeds; combined `mv` actually fell `3 → 0`, paired diff `-2 [-4..-1]`, `p = 1.0`, as 1-variable `K2` rules subsumed base 2-variable rules). On `SURVIVAL_RETAIN`'s law base, the exact same operators added `+49 [12..49]` minimal multi-variable laws (`p = 1/128`, `SURV − UNIF = +56 [19..58]`, `p = 1/128`). **99.5%** (`3,368 / 3,385`) of admitted `SURV` `K2` laws (`100%` of `416` `UNIF`) come from deductive `crit_pair`; `erase_lift` and `law_lgg` are refuted `96.5%–100%` of the time. Single-variable laws still represent `91.4%–97.0%` (median `92.3%`) of the combined `SURV` corpus.
* **Weak-β vs extensional-βη (`SURV` `K2` new med):** `384` `weak_beta`, `76` `ext_beta_eta`, `0` unresolved (1 single seed had `1` weak-classification unresolved; still `PROVED` under βη). `E3a` `K2` ground-sub audits (`560` samples): `SURV` `251 P / 0 R / 29 U`, `UNIF` `273 P / 0 R / 7 U` (`dag_err = 0`).
* **Representative verified 2-variable `K2` laws (`SURVIVAL_RETAIN` P16, `seed = 39019`, where `L1=L_xyx`, `L2=O`, `L3=W`, `L5=B`, `L8=M`, `L10=T`, `L13=M3`, `L17=C2`, `L33=W_arg`):**
  * `((L5 x0) ((L5 x0) x1)) -> ((L5 (L17 x0)) x1)` (`k2a`, `crit_pair`, uses `T2b`, `ext_beta_eta` — i.e., `B x (B x y) = B (C2 x) y`)
  * `((L1 (L5 x0)) x1) -> (x0 (x1 (L5 x0)))` (`k2b`, `crit_pair`, uses `T2b`, `weak_beta` — i.e., `L_xyx (B x) y = x (y (B x))`)
  * `((L33 x0) x1) -> (x0 (L8 x1))` (`k2b`, `crit_pair`, `weak_beta`)
  * `(L29 ((L5 x0) x1)) -> (x0 (x1 L8))` (`k2a`, `crit_pair`, uses `T2b`, `weak_beta`)
  * `((L16 (L2 x0)) x1) -> (L2 x0)` (`k2a`, `crit_pair`, `weak_beta`) and `((L16 (L10 x0)) x1) -> (L10 x0)` (`k2a`, `erase_lift`, `weak_beta`)
  * `(x0 (x1 (L0 L21))) -> (L9 ((L5 x0) x1))` (`k2b`, `crit_pair`, `ext_beta_eta`)

### 5.2 E3a Deductive Explanation of Ground Collisions (`H3c`)

On `300` uniformly strided active Tier 1 ground equations per seed (`2,100` per arm):

| Arm | `R_T2a` med (rate) | `R_T2ab` med (rate) | `R_T2ab_K2` med (rate) | `T2ab − T2a` (`p`) | `T2ab_K2 − T2ab` (`p`) | `T2ab_K2 − T2a` (`p`) |
|---|---:|---:|---:|---|---|---|
| `SURVIVAL_RETAIN` | `95` (31.7%) | `99` (33.0%) | **`102`** (34.0%) | `+6 [4..8]` (`1/128`) | `+3 [0..6]` (`1/64`) | **`+9 [6..14]`** (`1/128`) |
| `UNIFORM` | `34` (11.3%) | `39` (13.0%) | `41` (13.7%) | — | — | `+7 [5..14]` (`1/128`) |

All `2,898` explanation proofs (`5,796` structural rewrite traces) were verified `PROVED` (`0` bad). **Caveat (`D39-4`):** ~`2/3` of `SURV` ground collisions remain unexplained under the bounded rewrite check (mean `~1.07` steps per proof), and most of the `+9` gain over `R_T2a` comes from adding `Tier 2b` (`+6`) rather than `K2` (`+3 [0..6]`, `6/7` positive, `p = 1/64`).

### 5.3 E3b Online Incremental Law Feedback (16p, Refresh P4/P8/P12, `H3d`)

| Arm | `exec_allocs` | `theory_allocs` | `total_allocs` | `evals_saved` (hits) | `u_hard` | `beyond_SK7` | Verifier `db_ops` (endo / batch) | `theory` / `policy` / `rewrite` / **Total Wall (`s`)** | End State KB | Traces (`PROVED`) |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|
| `BASE_NO_LAW` | 1,198,816 | 0 | 1,198,816 | 0 (0) | 42 `[30..49]` | 5,207 | `0` / `0` | `0.000 / 2.415 / 0.000` / **`4.782`** | 0 | 0 |
| `FULL_ENDO_LAW_FB` | 1,199,103 | **0** | 1,199,103 | **533** `[440..597]` (684) | 43 `[34..45]` | 5,406 | `479,824` / `0` | `3.786 / 2.534 / 0.160` / `8.655` | 0 | 3,582 |
| `INCR_ENDO_LAW_FB` | 1,198,952 | **0** | 1,198,952 | **524** `[465..581]` (688) | 42 `[36..45]` | 5,426 | **`330,768`** / `0` | **`2.728`** `/ 2.519 / 0.203` / **`7.630`** | `5,006 KB` | 3,665 |
| `BATCH_LAW_FB_TOTAL_MATCHED` | 1,116,789 | 82,046 | 1,199,075 | 212 `[180..233]` (307) | 39 `[33..46]` | 4,983 | `0` / **`49,265`** | `0.310 / 2.277 / 0.049` / `4.857` | 0 | 1,473 |

* All `8,720` online traces (`3,582 + 3,665 + 1,473`) passed structural `RewriteTrace` verification and bank-level NF parity (`8,720/8,720`, `0` K/S viol.). Max per-seed total-budget gap was `966 <= 2,400`.
* **Key cost & null-discovery disclosures (`m39-D`, `D39-5`):** Switching from `FULL` to `INCR` online reduced theory verifier `db_ops` by `154,232 [110,474..171,166]` (`32.1%`, `7/7`, `p = 1/128`) and theory wall time by `0.9286 s [0.7705..3.5972]` (`28.0%`, `7/7`, `p = 1/128`). However, `INCR_ENDO_LAW_FB` is still **59.6% slower in total wall time than `BASE_NO_LAW`** (`7.630 s [6.178..8.555]` vs `4.782 s [4.448..5.843]`) while keeping a `5.0 MB` (`4,330–5,646 KB`) persistent state (and note endogenous verifier `db_ops` are not deducted from the SK allocation budget, unlike `BATCH`'s `73.6k–95.1k` `theory_allocs`). Discovery outcomes show **no statistically reliable gain**: `INCR − BASE` `u_hard = 0 [-7..+6]` (`p = 0.500`), `beyond_SK7 = +181 [-349..+435]` (`p = 19/128 = 0.1484`); `INCR − BATCH` `u_hard = +3 [-4..+7]` (`p = 11/64 = 0.1719`).

---

## 6. Study E4 — Extended 64-Period Autonomous Expansion (`4.8M exec_allocs`)

All 28 arm-seed runs executed strict JSON checkpoint reload every 16 periods (`P16 → P32 → P48 → P64`). Uninterrupted vs resumed continuation parity on `seed = 39019` was **`3/3` byte-exact** on both checkpoint SHA-256 and policy digest (`FIXED36_H9_SURV`: `eaea5e6b…`, `CONT68_H9_SURV`: `4f29db5d…`, `FIXED36_H9_UNIF`: `573592db…`). Max per-seed `exec_alloc` spread across all 4 arms was `1,164 <= 2,400`.

### 6.1 64-Period Arm Trajectory (Medians `[min..max]`, `n = 7`)

| Arm | Tools | `u_hard` P16 → P32 → P48 → P64 (`Δ32→64`) | `beyond_SK7` P32 → P64 (`Δ32→64`) | Block `Δ beyond_SK7` (`B1..B8`, med) | `mean_rd` | Core `wall_sec` | P64 `ckpt_kb` |
|---|---:|---|---|---|---:|---:|---:|
| `FIXED36_H9_SURV` | 36 | `42 → 49 → 53 → 57` (`+10 [3..14]`) | `9,183 → 15,966` (`+6,732 [6,120..7,378]`) | `3153 / 2188 / 2077 / 1852 / 1706 / 1719 / 1543 / 1556` | 1.03 | 18.07 s | 4,171 KB |
| `CONT68_H9_SURV` | 68 | `42 → 49 → 56 → 57` (`+7 [2..20]`) | `9,178 → 17,786` (`+8,230 [6,881..9,195]`) | `3153 / 2137 / 1879 / 2152 / 2056 / 2131 / 1969 / 1826` | **1.21** | 20.36 s | 4,749 KB |
| `FIXED36_H9_UNIF` | 36 | `22 → 26 → 30 → 31` (`+5 [5..9]`) | `6,813 → 12,407` (`+5,662 [3,620..6,154]`) | `1948 / 1719 / 1553 / 1492 / 1465 / 1443 / 1360 / 1410` | 0.97 | 6.16 s | 3,109 KB |
| `NO_REUSE_H21` | 0 | `15 → 24 → 29 → 33` (`+9 [8..14]`) | `29,127 → 50,181` (`+21,042 [20,454..21,164]`) | `9143 / 7424 / 6396 / 6059 / 5715 / 5290 / 5126 / 4824` | 0.00 | 45.69 s | 13,433 KB |

* **Exploratory `CONT68` vs `FIXED36` at P64:** Unlike at P32 (FKC-038 `H3b`), by P64 `CONT68_H9_SURV` pulled ahead of `FIXED36_H9_SURV` on `beyond_SK7` on **`7/7` seeds** (`+1,076 [370..3,143]`, `p = 1/128`), keeping block growth near `~1.8k–2.1k` while `FIXED36` halved from `3,153` (`B1`) to `1,543–1,556` (`B7–B8`), and maintained higher `mean_reuse_depth` (`+0.190`, `7/7`, `p = 1/128`). `u_hard` remained tied at median (`0 [-14..+13]`, `p = 0.5625`, though `CONT68` reached `max = 69` vs `61`). On `seed = 39019`, `CONT68` promoted `10` classic references (`L56 = V_alt` added beyond P16's `9`), `41` tools beyond `raw_sk_7`, and `36` untypable tools.
* **Non-specificity & baseline disclosures (`D39-6`):** `FIXED36` stays far ahead of `UNIF` (`+26 [15..28]`, `p = 1/128`) and `NO_REUSE_H21` (`+22 [18..28]`, `p = 1/128`) in **level** of `u_hard` at P64, and explores a nearly disjoint subspace (P64 `beyond_SK7` median Jaccard: `FIXED36 vs CONT68 = 0.2547`, `FIXED36 vs UNIF = 0.2098`, **`FIXED36 vs NO_REUSE_H21 = 0.0263`**, `CONT68 vs NO_REUSE_H21 = 0.0234`). However, `NO_REUSE_H21` reaches `~50,181` `beyond_SK7` (`~3.1×` `FIXED36`), and **both baselines also gain `u_hard` across P32→P64** (`NO_REUSE +9 [8..14]`, `UNIF +5 [5..9]` vs `FIXED36 +10 [3..14]`).
* **P64 ground-sub audits (`560` samples, `max_depth = 512`):** `FIXED36` `267 P / 0 R / 13 U`, `CONT68` `276 P / 0 R / 4 U` — **`dag_refuted = dag_invalid = dag_unresolved = 0`** across all 14 arm-seeds.

### 6.2 Persistent Endogenous + `K2` Knowledge Trajectory (`P16 → P64` Medians)

| Arm | Snapshot | Active Tier 1 (Retro.) | Superseded Cum. | `T2a + T2b` Min (`2v/3v`) | `K2` New Min (`mv`) | Combined Min (`mv`) | Endo `db_ops` / `wall` | P64 State MB (`ser_s`) |
|---|---|---|---:|---|---|---|---:|---:|
| `FIXED36_H9_SURV` | P16 | `9,365` (`0`) | 0 | `241` (`208+33`; `7/1`) | — | — | `341k` / `1.58 s` | — |
| `FIXED36_H9_SURV` | P32 | `19,728` (`725`) | 450 | `499` (`381+103`; `17/1`) | `1,624` (`91`) | `2,117` (`110`) | `555k` / `1.91 s` | — |
| `FIXED36_H9_SURV` | P48 | `28,420` (`994`) | 1,236 | `779` (`591+188`; `26/1`) | — | — | `588k` / `1.73 s` | — |
| `FIXED36_H9_SURV` | P64 | **`37,516`** (`1,012`) | 1,985 | **`1,034`** (`791+245`; `32/2`) | **`5,734`** (`252`) | **`6,789`** (`283`) | `892k` / `2.23 s` | `25.2 MB` (`4.41 s`) |
| `CONT68_H9_SURV` | P16 | `9,638` (`0`) | 0 | `236` (`209+27`; `7/1`) | — | — | `330k` / `1.59 s` | — |
| `CONT68_H9_SURV` | P32 | `21,090` (`1,936`) | 1,691 | `493` (`437+55`; `14/1`) | `1,500` (`94`) | `1,955` (`110`) | `526k` / `1.87 s` | — |
| `CONT68_H9_SURV` | P48 | `34,278` (`840`) | 2,521 | `760` (`646+96`; `18/1`) | — | — | `527k` / `2.29 s` | — |
| `CONT68_H9_SURV` | P64 | **`46,925`** (`990`) | 3,175 | **`986`** (`804+167`; `25/1`) | **`4,803`** (`181`) | **`5,753`** (`207`) | `889k` / `2.92 s` | `27.6 MB` (`1.95 s`) |

All `13,966` archived P64 endogenous universal laws and all `81,033` archived P64 `K2` universal laws were verified `PROVED` (`0` false `PROVED`, `0` K/S viol.; confirmed by independent NbE normalizer). In E4 `K2` derivation, `crit_pair` produced `686` `UNRESOLVED` checks across all snapshots (`0` `REFUTED`). On `7/56` E4 trajectory snapshots, `new_conjectures_tested - (new_conjectures_proved + new_conjectures_refuted) == 1` because `fkc039/run.py:2063-2065` omitted the `new_conjectures_invalid`/`new_conjectures_unresolved` counters when compacting E4 snapshots (none of those conjectures were admitted). **Memory growth caveat:** `PersistentEndoState` reaches `25.2–27.6 MB` (JSON) at P64 (and P64 `K2` adds e.g. `3.31 MB` JSON and `36.7 s` / `20.9M db_ops` on `FIXED36` `seed = 39019`).

---

## 7. Package Checksums & Verification Summary

* `fkc039/results/run.zip` (`12,442,419 B`): `10a3a23d5e4f9e824bdf230e70bc9e1f95045ce40e965d3ce5705d2acbc2393e`
* `fkc039/results/summary.json` (`8,286 B`): `c69dd01fd28e793eae95914370dab03eea4e98a4d23352c4aded09771ca3b052`
* `fkc039.verify --archive fkc039/results/run.zip`: **`PASS (0 errors)`** (`221.7 s`; E2 `5,337` laws / `1,078` ground-sub proved; E3a `3,801` `K2` laws / `2,898` explanation proofs; E3b `8,720` traces; E4 `13,966` P64 endo + `81,033` `K2` laws / `543` ground-sub proved / `3/3` live ckpt parity).
* Prior-phase regressions: `fkc038.verify` @ snapshot `3235e70` **PASS** (`75.14 s`); `fkc037.verify` @ snapshot `16fb0ac` **PASS** (`28.39 s`); `fkc036.verify fkc036/results` @ snapshot `a6c0866` **PASS CLEAN_EXACT RFC8259_STRICT** (`6/6` verdicts); `fkc034`–`fkc028` live **7/7 PASS**; `pytest fkc002` **18 passed** (`7.06 s`). Expected/pre-existing live-tree failures: `fkc038.verify` @ live raises `TypeError: verify_rewrite_trace() got an unexpected keyword argument '_law_cache'` (removed by Core v1.3.0 `m-C` fix); `fkc035.verify` @ live shows pre-existing `E3c simplification semantic failures: 2`.
