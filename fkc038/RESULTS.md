# FKC-038 Official Confirmatory Results — Endogenous Knowledge Development

* **Phase:** FKC-038 — Endogenous Knowledge Development (`protomind_core` v1.2.0)
* **Branch:** `research/protomind-fkc-038-endogenous-knowledge`
* **Parent Phase:** FKC-037 (`16fb0ac0e3844e498e6f6345498c3d0fe6e8fd78`, untouched; `fkc001/`–`fkc037/` untouched)
* **Prospective Registration Commit:** `0bcc14b071cefc05edacc0dac7366e0d9de3dc37` (locked prior to all code edits)
* **Frozen Code Commit:** `b41fd4da44f59702ff5630636f0c367e3087b98b` (`code_or_registry_dirty: false`)
* **Confirmatory Run:** `--scale 1.0`, `CPU_ONLY_ZERO_GRADIENT`, `1,221.11 s` wall clock, Python `3.13.2` (`Windows-11-10.0.26300-SP0`)
* **Confirmatory Seeds (prime, `n = 7`):** `[38011, 38039, 38047, 38053, 38069, 38083, 38113]` (pilot seed `38003` strictly excluded and verified absent from all result JSONs)
* **Independent Strict Verifier (`fkc038.verify`):** **`PASS (0 errors)`** (`68.97 s`)
* **Independent Blind Review (`fkc038-blind-review`):** **`PASS_WITH_DISCLOSURES`** (`0 CRITICAL`, `0 MAJOR`, `3 MINOR`, `9 DISCLOSURE`)
* **Official Tally:** **`7 SUPPORTED / 3 NOT_SUPPORTED`** (`10` preregistered hypotheses; zero post-hoc threshold edits)

---

## 1. Official Verdict Table (10 Preregistered Hypotheses)

All one-sided Wilcoxon signed-rank `p`-values are exact enumeration over `2^7 = 128` sign assignments (verified independently with `fractions.Fraction`).

| ID | Study | Verdict | Criteria Passed | Primary Quantitative Evidence (Median `[min..max]`, exact `p`) |
|---|---|---|---:|---|
| **H1a** | E1 | **SUPPORTED** | 10 / 10 | `0` `fkc*` imports in core; verifier stdlib-only (`enum`, `json`); lazy PEP 562 OK; engine equiv `0` mismatches (`20,134` trees + `750` `u_ext` + `500` derived); `26/26` controls exact (`4/15/2/3/2`); `m7` round-trip `0/14` failures |
| **H1b** | E1 | **SUPPORTED** | 11 / 11 | FKC-037 archive intact: `10,573` DAG nodes, `3,082` E3 laws (`0` K/S viol.), `734` E4 online traces (`504` weak-β / `230` βη); FKC-036 archive intact: `588` IPC lemmas (`588` strict principal) — `0` not-proved |
| **H2a** | E2 | **SUPPORTED** | 9 / 9 | `SURVIVAL_RETAIN` P16 at `sk_eval_allocs = 0`: `9,341 [8,991..9,895]` unique pure-tool ground eqs; `1,431/1,431` direct mult-table eqs `PROVED`; `1,400/1,400` ground samples `PROVED`; `238 [226..264]` minimal universal laws (`0` bad, `0` K/S viol.); ground-sub `dag_err = 0`, `0` refuted |
| **H2b** | E2 | **SUPPORTED** | 2 / 2 | Finite support `≠` universality: `sup >= 2` conjecture refutation fraction `0.7383 [0.7361..0.7568]` across `1,899 [1,830..2,065]` tested conjectures/seed (`9,953 REFUTED / 3,438 PROVED` total across 7 seeds) |
| **H2c** | E2 | **SUPPORTED** | 1 / 1 | `SURVIVAL_RETAIN` P16 novel universal laws outside the 6 fixed batch templates and not subsumed by batch `T_min` within 6 steps: `209 [193..231]` per seed (`7/7 >= 20`) |
| **H3a** | E3 | **NOT_SUPPORTED** | 16 / 17 | All substantive expansion criteria passed (P32−P16 `u_hard = +9 [4..11]`, `p = 1/128`; `beyond_SK7 = +3,958 [3,426..4,336]`, `p = 1/128`; Jaccard vs `NO_REUSE_H21` `0.0291`; vs `UNIF` `+19`, `p = 1/128`; vs `NO_REUSE` `+19`, `p = 1/128`; 3/3 ckpt parity exact), **but** `p32_ground_sub_dag_errors_m5` failed with `dag_unresolved = 2` (`0 REFUTED`, `0 INVALID_EVIDENCE`; see §4.2 & `D1`) |
| **H3b** | E3 | **NOT_SUPPORTED** | 2 / 4 | `CONT68` vs `FIXED36` raised `mean_reuse_depth` (`+0.2108`, `7/7`, `p = 1/128`), **but** late `P25–32` `beyond_SK7` diff was `+106 [-466..+735]` (`5/7 > 0`, `p = 15/64 = 0.234375`) |
| **H4a** | E4a | **SUPPORTED** | 7 / 7 | Online `ENDO_LAW_FB` at `theory_allocs = 0` saved `493 [383..548]` `eval_demand` calls (`7/7 >= 50`, median `>= 100`); `4,713/4,713` total online traces `PROVED` (`3,314` ENDO + `1,399` BATCH) with `4,713/4,713` bank-level NF exact match; max total-budget gap `1,026 <= 2,400` |
| **H4b** | E4a | **NOT_SUPPORTED** | 2 / 4 | `ENDO_LAW_FB` beat `BATCH_LAW_FB_TOTAL_MATCHED` on `evals_saved` (`+275 [157..371]`, `7/7`, `p = 1/128`), **but NOT** on `u_hard` (`-1 [-9..+4]`, `3/7 > 0`, `p = 99/128 = 0.7734375`) |
| **H4c** | E4b | **SUPPORTED** | 2 / 2 | Matched-horizon (`H = 9`) transfer: `ALL_28_H9_SURVIVAL` beat `ALL_28_H9_UNIFORM` on `new_u_hard` (`5` vs `3`, paired median diff `+3 [2..6]`, `7/7`, `p = 1/128`), resolving FKC-037 `D8` |

---

## 2. Provenance & Achievement-Level Classification

| Component | Provenance Tag | Achievement Level |
|---|---|---|
| Pure `{S, K}` combinator engine (`sk_engine.py`), de Bruijn verifier (`verifier.py`), demand-driven budget limits | `HUMAN_SPECIFIED_PRIOR` | Fixed initial algebraic & formal-verification primitives |
| Goal-free normalization-survival policy updater, tool promotion heuristic, endogenous anti-unification / abstraction operators (`shared_abs`, `erase_abs`, `plotkin_lgg`, `iter_lift`), lossless backward subsumption | `HUMAN_SPECIFIED_PRIOR` | Fixed computational operators (zero external world knowledge, zero problem targets) |
| Experimental registries, runner, independent verifier, blind audit probes (`fkc038/*`) | `EXTERNAL_RESEARCH_AGENT` | Research methodology & verification harness |
| Reference panels (`raw_sk_7`, `u_core`, `u_ext`, `u_hard`, `u5_a3`), classic combinator label lookup (`CLASSIC_REF_MAP`), post-hoc taxonomy/typability | `EVALUATOR_ONLY` | Strictly post-hoc scoring; zero import or access from `protomind_core` |
| Survival policy tables, promoted tool DAGs (`L0..L67`), collision-derived Tier 1 ground equations, verified Tier 2a/2b universal laws, online rewrite traces | `PROTOMIND_CORE_GENERATED` | Parameter learning + autonomous synthesis of verified pure-`{S,K}` functions & algebraic laws from own experience (NOT autonomous modification of learning rules) |

---

## 3. Study E1 — `protomind_core` v1.2.0 Hardening & Remediation of `m1`–`m8`

All 8 `MINOR` findings from FKC-037 blind review were structurally remediated in `protomind_core` v1.2.0 and `fkc038/{run,verify}.py`:

* **`m1`:** Removed dead `require_law_recheck` parameter and caller `"status"` label-trusting path from `verify_rewrite_trace`; `infer_single_step_witness` requires `lemma_db` unconditionally (`INVALID_EVIDENCE("missing_lemma_db_for_law_recheck")` if absent).
* **`m2`:** Enforced exact substitution key-set equality (`extra_subst_var` rejects unused or duplicate int/str keys).
* **`m3`:** `verify_sk_dag_nodes` tracks `unresolved_ids` and `refuted_ids`, propagating parent `UNRESOLVED` to child `UNRESOLVED("unresolved_parent")` when neither missing parent is invalid/refuted.
* **`m4`:** Added `is_type_instance(principal, claimed)` and `require_principal=False` to `verify_ipc_lemma_library` (valid non-principal instances → `PROVED` default, `INVALID_EVIDENCE("*_non_principal_instance")` in strict mode; non-instances → `REFUTED`).
* **`m5`:** `_indep_ground_sub_audit` explicitly surfaces `dag_refuted`, `dag_invalid`, `dag_unresolved`, plus stores `audit_dag` and `samples` for live replay (directly caught the `CONT68` `eid=4421` depth limit in E3!).
* **`m6`:** `fkc038.verify` live-recomputes engine equivalence, `m7` round-trip, 26-control battery, E3 3-mode checkpoint parity, and E2/E3 ground-sub sample replays (residual gaps noted as `m-B` in `REVIEW_RECORD.md`).
* **`m7`:** Exact de Bruijn level `_format_canon_lambda` and beta-preserving `_bracket_abs` (free-variable-free `K` shortcut, no η-rule) + `_lower_inner_lams` + `key_to_sk_term` (`14/14` round-trip PASS; blind reviewer verified `1,500/1,500` random βη-normal keys).
* **`m8`:** `_law_cache` and `_weak_cache` keyed by immutable content tuples (`lhs`, `rhs`, `max_law_steps`, referenced `lemma_db`/`lemma_sk` entries; residual caller-boundary edge cases noted as `m-C`).
* **26-control battery (`26/26` exact):** `4` `semantic_refuted`, `15` `invalid_evidence`, `2` `valid_soundness`, `3` `divergence_boundary`, `2` `diverging_context_rewrites`.
* **Prior-archive re-audit:** FKC-037 `run.zip` (`aef5fcd4…ae2c`, intact): `10,573` DAG nodes, `3,082` E3 laws (`0` K/S viol.), `734` E4 traces (`504` weak-β, `230` βη) — `0` bad. FKC-036 `run.zip` (`e4c76e6b…a54d`, intact): `588/588` IPC lemmas `PROVED` (and `588/588` strict principal).

---

## 4. Study E2 — Endogenous Collision-Derived Knowledge (P16, `1.2M exec_allocs`)

### 4.1 Core Yield & Support-Stratified Refutation (`H2a`, `H2b`)

Endogenous extraction runs purely over existing `app_cache` / `alternative_constructions` collisions (`sk_eval_allocs = 0`, verified by instrumentation probe: `0` `eval_demand` calls inside `extract_endogenous_knowledge`). **It is NOT cost-free:** non-zero verifier `db_ops`, `db_steps`, calls, wall times, and JSON representation bytes are reported below.

| Arm (P16, `36` tools) | `u_hard` med | `alt_constructions` med | Tier 1 Ground Eqs med | Direct Mult `L_a L_b = L_c` | Conjectures Tested med | `sup >= 2` Refuted Frac med | Tier 2a Min (reducing) | Tier 2b Min (balanced) | Universal Min Total | Weak-β / Ext-βη med |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `SURVIVAL_RETAIN` | **35** `[29..41]` | 11,025 | **9,341** `[8,991..9,895]` | 193 (`1,431/1,431` P) | 2,099 `[2,042..2,271]` | **0.7383** `[0.7361..0.7568]` | 208 `[195..223]` | 28 `[26..41]` | **238** `[226..264]` | 171 / 66 |
| `UNIFORM` | 22 `[21..24]` | 5,181 | 4,637 `[3,750..5,468]` | 233 (`1,619/1,619` P) | 1,123 `[893..1,416]` | **0.8860** `[0.8701..0.9006]` | 85 `[68..108]` | 8 `[5..12]` | 90 `[73..116]` | 63 / 25 |

**Support-Stratified Refutation Table (Sum across 7 seeds, P16):**

| Arm | Stratum | `PROVED` sum (med) | `REFUTED` sum (med) | `INVALID` / `UNRES` | Empirical Refutation Rate |
|---|---|---:|---:|---:|---:|
| `SURVIVAL_RETAIN` | `sup = 2` | 708 (95) | 3,135 (453) | 0 / 0 | **81.6%** |
| `SURVIVAL_RETAIN` | `sup = 3–4` | 1,300 (187) | 4,321 (605) | 0 / 0 | **76.9%** |
| `SURVIVAL_RETAIN` | `sup >= 5` | 1,430 (200) | 2,497 (359) | 0 / 0 | **63.6%** |
| `SURVIVAL_RETAIN` | **`all sup >= 2`** | **3,438 (497)** | **9,953 (1,418)** | **0 / 0** | **74.3%** (seed med `0.7383`) |
| `UNIFORM` | `sup = 2` | 304 (40) | 2,041 (297) | 0 / 0 | **87.0%** |
| `UNIFORM` | `sup = 3–4` | 281 (39) | 2,808 (417) | 0 / 0 | **90.9%** |
| `UNIFORM` | `sup >= 5` | 303 (44) | 1,931 (259) | 0 / 0 | **86.4%** |
| `UNIFORM` | **`all sup >= 2`** | **888 (122)** | **6,780 (942)** | **0 / 0** | **88.4%** (seed med `0.8860`) |

Even conjectures supported by **`>= 5` distinct ground collisions** were refuted **63.6%** of the time under `SURVIVAL_RETAIN` (**86.4%** under `UNIFORM`), directly demonstrating why formal verification must separate finite ground support from universal validity.

* **By conjecture generator (P16 `SURVIVAL_RETAIN`, 7-seed sum):** `shared_abs` (`1,853 P / 5,409 R`), `erase_abs` (`1,492 P / 3,649 R`), `iter_lift` (`276 P / 1,159 R`), `plotkin_lgg` (`93 P / 895 R`).
* **Arity & structural composition (`SURVIVAL_RETAIN` P16, per `D4`):** `95.1%–97.8%` (median `97.6%`) of minimal universal laws are 1-variable (`220–251`/seed); `5–13`/seed are multi-variable (`4–12` 2-var; `1` 3-var on 6/7 seeds). Medians: `14` non-linear, `96` variable-dropping (`91–107`), `12` variable-headed.
* **Ground-sample & ground-sub audits (P16):** `1,400/1,400` `SURVIVAL_RETAIN` and `1,400/1,400` `UNIFORM` Tier 1 random ground samples `PROVED` (`0 R`, `0 U`). Independent ground-substitution audits: `SURVIVAL_RETAIN` `269 P / 0 R / 11 U` (`dag_err = 0`); `UNIFORM` `267 P / 0 R / 13 U` (`dag_err = 0`).

### 4.2 Bilateral Endogenous vs Batch Complementarity & Full Cost Ledger (`H2c`)

| Arm & Snapshot | Endo Min med | Batch Min med | Endo Outside 6 Templates & Not Subsumed by Batch | Batch Not Subsumed by Endo | Endo `sk_eval_allocs` / `db_ops` / Wall / Bytes (med) | Batch `theory_allocs` / Wall / Bytes (med) |
|---|---:|---:|---:|---:|---|---|
| `SURVIVAL_RETAIN` P8 | 111 | 82 | 99 `[96..109]` | 53 `[47..56]` | `0` / `121,432` / `1.037 s` / `37.8 KB` | `30,093` / `0.102 s` / `14.3 KB` |
| `SURVIVAL_RETAIN` P16 | **238** | 168 | **209 `[193..231]`** | 112 `[88..115]` | `0` / **`465,400`** / **`2.312 s`** / `81.1 KB` | **`46,337`** / `0.156 s` / `29.0 KB` |
| `UNIFORM` P8 | 39 | 66 | 32 `[26..40]` | 56 `[46..79]` | `0` / `84,244` / `0.630 s` / `13.4 KB` | `33,605` / `0.112 s` / `11.3 KB` |
| `UNIFORM` P16 | 90 | 130 | 68 `[54..80]` | 91 `[68..100]` | `0` / `404,080` / `1.076 s` / `30.8 KB` | `48,594` / `0.164 s` / `22.2 KB` |

* **Breakdown of `SURVIVAL_RETAIN` P16 endogenous wall time (`2.312 s` med):** candidate formation `1.654 s`, verification `0.315 s` (`2,488` calls, `14,148` `db_steps`, `465,400` `db_ops`), head-indexed subsumption prune `0.337 s`, weak/ext classification `0.010 s`.
* **Interpretation:** Endogenous extraction and batch probing are **genuinely complementary**: each finds >100 verified laws that are not joinable within 6 rewrite steps of the other (`D4`). Endogenous extraction eliminates `sk_engine` batch allocations (`0` vs `46.3k`), trading them for **~15× higher wall-clock time** (`2.31 s` vs `0.16 s`) and ~`465k` verifier `db_ops` (`D2`).

### 4.3 Representative `m7`-Fixed Knowledge Catalog (`SURVIVAL_RETAIN`, P16, `seed = 38011`)

Promoted tools: `36` (`8` classic references: `L1=L_xyx`, `L2=O`, `L3=W`, `L6=B`, `L8=M`, `L10=T`, `L13=M3`, `L23=C2`; `14` beyond `raw_sk_7`; `17` untypable). In E3 `CONT68` P32 (`seed = 38011`), `68` tools include a 9th classic (`L49 = V_alt = lam x0 x1 x2. (x2 (x0 x1))`), `41` beyond `raw_sk_7`, `36` untypable.

**Sample template-free endogenous universal laws (all `outside_batch_templates = True`, `sk_eval_allocs = 0`):**

| Rule | Tier | Generator | Support | Class | Note |
|---|---|---|---:|---|---|
| `((L10 x0) x1) -> (x1 x0)` | `2a` reducing | `iter_lift` | 5 | `weak_beta` | Defining rule for Thrush (`T`) |
| `((L2 x0) x1) -> (x1 (x0 x1))` | `2b` balanced | `plotkin_lgg` | 28 | `weak_beta` | Defining rule for Owl (`O`), non-linear |
| `((L23 x0) x1) -> (x0 (x0 x1))` | `2b` balanced | `iter_lift` | 2 | `weak_beta` | Defining rule for Church `2` (`C2`, beyond batch `max_tools_2var=16`) |
| `((x0 x1) x0) -> ((L1 x0) x1)` | `2b` balanced | `iter_lift` | 4 | `weak_beta` | Variable-headed, non-linear |
| `(((L4 L22) x0) x1) -> x0` | `2a` reducing | `iter_lift` | 3 | `weak_beta` | Composite `K`-cancellation |
| `(x0 x0) -> (L8 x0)` | `2b` balanced | `shared_abs` | 10 | `ext_beta_eta` | Mockingbird (`M`) fold |
| `((L10 x0) x0) -> (L8 x0)` | `2a` reducing | `shared_abs` | 2 | `ext_beta_eta` | Cross-tool identity `T x x = M x` |

**Top non-panel inner-lambda hubs (exact `m7` de Bruijn levels):** `eid=1421` `lam x0 x1. (x1 (lam x2. x0))` (`271` bank children), `eid=1947` `lam x0 x1. (x1 (lam x2 x3. x0))` (`137`), `eid=789` `lam x0. (x0 (lam x1 x2. x0))` (`110`), `eid=439` `lam x0. (x0 (x0 (lam x1. x1)))` (`52`).

---

## 5. Study E3 — Extended 32-Period Autonomous Expansion (`2.4M exec_allocs`)

All 35 arm-seed runs executed live strict JSON checkpoint reload at `P8 → P16 → P24 → P32`. Uninterrupted vs 3-split checkpoint continuation parity on `seed = 38011` was **3/3 byte-exact** (`FIXED36_H9_SURV`: `f3ff7520…`, `CONT68_H9_SURV`: `d5b08c6e…`, `FIXED36_H9_UNIF`: `1df59469…`). Max per-seed `exec_alloc` spread across all 5 arms was `1,186 <= 2,400`.

### 5.1 Three-Way Saturation Summary (Medians across 7 seeds)

| Arm | Tools | P16 → P32 `u_hard` (`Δ`) | P16 → P32 `beyond_SK7` (`Δ`) | Block `Δ beyond_SK7` (B1/B2/B3/B4) | Block `Δ u_hard` (B1/B2/B3/B4) | P32 `sigs` | `mean_rd` | P32 `ape` / `hit` / `col` | Core `wall_sec` | P32 `ckpt_kb` |
|---|---:|---|---|---|---:|---:|---:|---|---:|---:|
| `FIXED36_H9_SURV` | 36 | `35 → 44 (+9)` | `5,073 → 9,299 (+3,958)` | `2,918 / 2,194 / 2,121 / 1,870` | `26 / 8 / 3 / 4` | 142 | 1.03 | `69.0 / 0.859 / 0.697` | 8.62 s | 2,548 KB |
| `CONT68_H9_SURV` | 68 | `34 → 43 (+7)` | `5,202 → 9,357 (+4,001)` | `2,918 / 2,235 / 1,822 / 1,987` | `26 / 7 / 5 / 3` | **151** | **1.22** | `70.0 / 0.842 / 0.704` | 8.19 s | 2,665 KB |
| `FIXED36_H11_SURV` | 36 | `25 → 32 (+7)` | `4,035 → 8,480 (+4,038)` | `1,878 / 2,279 / 2,153 / 1,897` | `15 / 9 / 4 / 4` | 138 | 0.81 | `69.1 / 0.935 / 0.727` | 12.40 s | 2,482 KB |
| `FIXED36_H9_UNIF` | 36 | `22 → 26 (+3)` | `3,129 → 6,082 (+2,654)` | `1,903 / 1,442 / 1,357 / 1,297` | `19 / 3 / 2 / 1` | 130 | 1.03 | `125.6 / 0.910 / 0.619` | 2.64 s | 1,376 KB |
| `NO_REUSE_H21` | 0 | `15 → 24 (+9)` | `16,629 → 29,277 (+12,635)` | `8,990 / 7,536 / 6,516 / 6,095` | `8 / 7 / 5 / 5` | **151** | 0.00 | `39.6 / 0.989 / 0.484` | 17.40 s | 7,490 KB |

* **Three-way saturation finding:** FKC-037's P14–P16 `u_hard` plateau was **not** final saturation. Under `FIXED36_H9_SURV`, `u_hard` grew `+9 [4..11]` (`p = 1/128`, 7/7 positive) and `beyond_SK7` grew `+3,958` (`p = 1/128`) from P16 to P32 with gently tapering block rates (`2,918 → 2,194 → 2,121 → 1,870`), steady `allocs_per_eval` (`66.2 → 69.0`), rising collision rate (`0.596 → 0.697`), and steadily broadening structural signatures (`107 → 125 → 134 → 142`).
* **Continued promotion (`CONT68` vs `FIXED36`, `H3b`):** Promoting 32 additional tools (`36 → 68`) reliably increased `mean_reuse_depth` (`1.22` vs `1.03`, `+0.2108`, `p = 1/128`) without throughput dilution (`ape 70.0` vs `69.0`), but did **not** yield a consistent late `P25–32` `beyond_SK7` gain (`+106 [-466..+735]`, `5/7`, `p = 0.2344`) or median `u_hard` gain (`-3`, `3/7`, `p = 0.3906`, though max seed hit `59` vs `48`).
* **Horizon relaxation (`H = 11` vs `H = 9`):** Lowered `u_hard` on `7/7` seeds (`-10 [-19..-8]`, `p = 1.0`) and slightly lowered `sigs` (`-12`, `p = 0.9453`), contradicting the single-seed pilot hint.
* **Median P32 `beyond_SK7` Jaccard matrix:** `FIXED36 vs CONT68 = 0.3977`; `FIXED36 vs H11 = 0.1808`; `FIXED36 vs UNIF = 0.1707`; **`FIXED36 vs NO_REUSE_H21 = 0.0291`**; `CONT68 vs NO_REUSE_H21 = 0.0282`; `UNIF vs NO_REUSE_H21 = 0.0199` (disjoint compositional sub-universes!).

### 5.2 Diagnosis of `H3a` Single Unmet Criterion (`p32_ground_sub_dag_errors_m5`, `D1`)

* **E3 P32 ground-sub audits (`560` samples total across 14 arm-seeds):** `FIXED36_H9_SURV`: `269 P / 0 R / 11 U` (`dag_err = 0`); `CONT68_H9_SURV`: `269 P / 0 R / 11 U` (`dag_refuted = 0`, `dag_invalid = 0`, **`dag_unresolved = 2`**).
* **Exact root cause:** On `CONT68_H9_SURV` `seed = 38039`, random witness node `eid = 4421` (`1616 @ 3750`) hit `db_normalize`'s default `max_depth = 96` (`verifier.py:345`, not forwarded by `verify_sk_dag_nodes` at `:542`), returning `UNRESOLVED('normalize_db_depth')`. Its child `eid = 8394` (`93 @ 4421`) cleanly propagated `UNRESOLVED('unresolved_parent')` via the `m3` fix. Independent re-check at `max_depth = 400` verified `eid = 4421` as **`PROVED`** with exact canonical key match in **173 steps** (confirmed by independent NbE normalizer).
* **Verdict discipline:** Because the preregistered criterion requires `dag_refuted + dag_invalid + dag_unresolved == 0`, **`H3a` remains `NOT_SUPPORTED (16/17)`** with zero post-hoc relaxation.

### 5.3 Endogenous Knowledge Growth Trajectory (P8 → P32 Medians)

| Arm | Snapshot | Tools | Tier 1 Ground Eqs | Direct Mult | Universal Min (`2a + 2b`) | `sup >= 2` Refuted Frac | Verifier `db_ops` | Wall (`s`) | JSON Bytes |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| `FIXED36_H9_SURV` | P8 / P16 / P24 / P32 | 28/36/36/36 | 3,839 / 9,341 / 14,634 / **19,897** | 129 / 193 / 194 / 194 | 111 / 238 / 363 / **465** (`364+91`) | 0.738 / 0.738 / 0.760 / 0.763 | 121k / 329k / 570k / 834k | 1.30 / 2.56 / 4.12 / 6.49 | 38 / 82 / 126 / 161 KB |
| `CONT68_H9_SURV` | P8 / P16 / P24 / P32 | 28/44/60/68 | 3,839 / 9,239 / 14,654 / **19,990** | 129 / 273 / 547 / **855** | 111 / 238 / 338 / **429** (`388+42`) | 0.738 / 0.749 / 0.756 / 0.767 | 121k / 305k / 448k / 874k | 0.76 / 2.47 / 3.44 / 5.29 | 38 / 82 / 116 / 146 KB |

At P32, all `6,310` admitted universal laws (`FIXED36`: `2,378` weak-β + `887` ext-βη; `CONT68`: `2,284` weak-β + `761` ext-βη; `0` unresolved) and all `7,563` direct mult-table entries (`1,438` + `6,125`) were verified `PROVED` (`0` bad).

---

## 6. Study E4 — Online Endogenous Law Utilization & Matched-Horizon Transfer

### 6.1 E4a Online Feedback (16p, Refresh P4/P8/P12, Medians across 7 seeds)

| Arm | `exec_allocs` | `theory_allocs` | `total_allocs` | `unique_evals` | Law Hits | `evals_saved` | `u_hard` | `beyond_SK7` | `endo_db_ops` | Total `wall_sec` (`theory` / `policy` / `rewrite`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `BASE_NO_LAW` | 1,198,962 | 0 | 1,198,962 | 17,893 | 0 | 0 | 35 `[29..41]` | 5,073 | 0 | `4.48 s` (`0.00 / 2.33 / 0.00`) |
| `ENDO_LAW_FB` | 1,199,117 | **0** | 1,199,117 | 16,951 | **647** | **493 `[383..548]`** | 37 `[26..41]` | 4,980 | **397,487** | **`7.23 s`** (`2.44 / 2.30 / 0.16`) |
| `BATCH_LAW_FB_TOTAL_MATCHED` | 1,118,330 | 80,961 | 1,199,103 | 15,888 | 299 | 207 `[145..226]` | 37 `[35..40]` | 4,880 | 0* | `4.23 s` (`0.29 / 1.92 / 0.05`) |

\*Batch `discover_laws` verifier ops are not separately itemized (`D2`).

* **All `4,713` online traces** (`3,314` `ENDO_LAW_FB` + `1,399` `BATCH_LAW_FB_TOTAL_MATCHED`) passed both structural `RewriteTrace` verification **and** bank-level NF agreement (`4,713 P / 0 M / 0 U`, `0` K/S violations).
* **Critical trade-off (`H4b`, `D2`, `D3`):** `ENDO_LAW_FB` saved **2.4× more `eval_demand` calls** than `BATCH` (`+275`, `p = 1/128`), and avoided spending `80,961` `theory_allocs`, **but** (a) delivered **no net `u_hard` advantage** over `BATCH` (`-1`, `p = 0.7734`) or `BASE` (`-1`, `p = 0.6094`), slightly lowering `beyond_SK7` vs `BASE` (`-149`, `p = 0.9766`), and (b) cost **61% more total wall time** than `BASE` (`7.23 s` vs `4.48 s`, `2.44 s` theory extraction vs `0.29 s` for `BATCH`). Thus `evals_saved` is **not** a net compute-time saving.

### 6.2 E4b Matched-Horizon External Solver Transfer (`200k exec_allocs`, Resolves FKC-037 `D8`)

| Condition | Tools `k` | Horizon `H` | Policy | `new_u_hard` med `[min..max]` | `tot_u_hard` | `new_u5_a3` | `new_beyond_SK7` | `unique_evals` | `ape` | `wall_sec` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `ALL_28_H7_UNIFORM` | 28 | 7 | uniform | 4 `[1..7]` | 6 | 5 | 257 | 1,794 | 111.2 | 0.176 s |
| `ALL_28_H7_SURVIVAL` | 28 | 7 | survival | **10 `[7..16]`** | 12 | 9 | 507 | 2,640 | 75.5 | 0.315 s |
| `ALL_28_H9_UNIFORM` | 28 | 9 | uniform | 3 `[1..5]` | 4 | 1 | 167 | 1,789 | 111.4 | 0.177 s |
| `ALL_28_H9_SURVIVAL` | 28 | 9 | survival | **5 `[4..9]`** | 7 | 7 | 413 | 2,635 | 75.7 | 0.309 s |
| `COMPACT_8_H9_UNIFORM` | 8 | 9 | uniform | 6 `[3..11]` | 7 | 9 | 487 | 2,298 | 86.8 | 0.222 s |
| `PRIM_ONLY_H15_UNIFORM` | 0 | 15 | uniform | 5 `[3..7]` | 5 | 21 | 2,216 | 7,803 | 25.5 | 1.828 s |

* `ALL_28_H9_SURVIVAL` vs `ALL_28_H9_UNIFORM`: median diff **`+3 [2..6]`** (`7/7`, `p = 1/128`) → **`H4c SUPPORTED`**.
* `ALL_28_H7_SURVIVAL` vs `ALL_28_H7_UNIFORM` (obs): median diff **`+8 [2..12]`** (`7/7`, `p = 1/128`).
* `ALL_28_H9_UNIFORM` vs `ALL_28_H7_UNIFORM` (obs): median diff `0 [-6..+2]` (`p = 0.7813`).
* `ALL_28_H9_SURVIVAL` vs `PRIM_ONLY_H15_UNIFORM` (obs): median diff `-1 [-2..+5]` (`p = 0.2500`). Survival solver uses ~`1.8×` wall time of uniform at matched `H` (`D9`), yet still ~`6×` faster than `PRIM_ONLY_H15`.

---

## 7. Package Checksums & Verification Summary

* `fkc038/results/run.zip` (`7,069,597 B`): `980e58bf43f37f60717a3a1e0b1752a2bf75b62c280001ea058770bcf634efd8`
* `fkc038/results/summary.json` (`6,508 B`): `6e1570f14af67eb63eeaa4df5840920a763c02ed26c445abfd8142387a08bb34`
* `fkc038.verify`: `PASS (0 errors)` (`68.97 s`; `9,742` DAG nodes, `8,642` universal laws, `4,713` online traces, `1,120` ground-sub live replays, `3/3` checkpoint parity).
* Prior-phase regressions: `fkc037.verify` on detached `16fb0ac` snapshot **PASS** (`26.62 s`); `fkc036.verify` on detached `a6c0866` snapshot **PASS** (`30 s`); `fkc034`–`fkc028` **7/7 PASS**; `pytest fkc002` **18 passed**; `fkc035` pre-existing `E3c = 2`; live-tree `fkc037.verify` fails only on expected v1.2.0 `code_sha256` and `control_battery` (`17 → 26`) updates.
