# FKC-037 Official Results — ProtoMindCore v1.1.0 & Autonomous Knowledge Expansion

* **Phase:** FKC-037 (`research/protomind-fkc-037-core-v1-1-expansion`)
* **Core package:** standalone `protomind_core` **v1.1.0** (`CPU_ONLY_ZERO_GRADIENT`, pure `{S, K}` combinatory logic)
* **Parent frozen phase:** FKC-036 (`a6c08666b40d57b974149c9fc6357300bc20cb90`, untouched; `fkc036/results/run.zip` SHA-256 `e4c76e6bbc584139d140b7e036cc41b305b426fc46356b6ad81023a29749a54d`)
* **Prospective registration commit:** `45019c4135a045ae20cedec99a34e5f19195d5a9` (`fkc037/registry/*.json`, `REGISTRATION_SHA256SUMS`, `fkc037/AGENTS.md`)
* **Frozen code commit:** `0bd9399ed7a2ad1c5cdaec1d7d6d1c99013063fa` (`code_or_registry_dirty = false` during confirmatory run)
* **Confirmatory seeds (`n = 7`):** `[37061, 37087, 37097, 37117, 37123, 37139, 37159]` (pilot seed `37003` strictly excluded)
* **Statistical test:** exact one-sided Wilcoxon signed-rank (`zeros` dropped, `average_rank` for ties), `alpha = 0.015625` (`1/64`; min attainable `p` at `n = 7` is `0.0078125 = 1/128`)
* **Total confirmatory runtime:** `785.7024 s` (`13m 09s` wall) on Python `3.13.2` (`Windows-11-10.0.26300-SP0`)
* **Independent verifier:** `python -B -m fkc037.verify --pkg fkc037/results` → **`PASS`** (`25.777 s`, 0 errors)
* **Independent blind review:** **`PASS_WITH_DISCLOSURES`** (`0 CRITICAL`, `0 MAJOR`, `8 MINOR`, `8 DISCLOSURE`; see `fkc037/REVIEW_RECORD.md`)
* **Official verdict tally:** **5 SUPPORTED / 3 NOT_SUPPORTED** (out of 8 prospectively registered hypotheses)

---

## 1. Provenance & Information Boundary Classification

| Component | Provenance Category | Notes |
|---|---|---|
| `{K, S}` demand-driven evaluator (`protomind_core/sk_engine.py`) | `HUMAN_SPECIFIED_PRIOR` | Minimal initial combinatory primitives; unchanged from FKC-036 (`4782b826...`) |
| 4-valued verifier (`protomind_core/verifier.py`) | `HUMAN_SPECIFIED_PRIOR` | Stdlib-only (`enum`, `json`); lazy-imported with zero `core`/`sk_engine` load |
| Core v1.1.0 loop, policies, law discovery (`protomind_core/core.py`) | `EXTERNAL_RESEARCH_AGENT` | Goal-free `survival` (default), `hindsight`, `uniform`, `policy_retain`, online law feedback; zero `fkc*` imports |
| Discovered bank combinators, compiled DAG tools, strict `d × d` laws, online `RewriteTrace`s | `PROTOMIND_CORE_GENERATED` | Constructed strictly from `{S, K}` experience with zero evaluator exposure |
| `RawSK_{<=7}`, `U_core`, `U_ext`, `U_hard` (`350`: `230` typable / `120` untypable), `U5_a3`, `CLASSIC_REF_MAP`, behavioral taxonomy | `EVALUATOR_ONLY` | Computed strictly post-hoc inside `fkc037/run.py` and `fkc037/verify.py` |
| Separate IPC(`→`) principal-type checker | `HUMAN_SPECIFIED_PRIOR` / audit-only | Kept strictly separate from untyped `{S, K}` learning; used only for read-only FKC-036 re-audit |

**Achievement level distinction:** Within FKC-037, the Core autonomously synthesizes new permanent compiled `{S, K}` DAG combinators, learns action-preference tables online (parameter learning), and extracts/applies verified equational rewrite laws. It does **not** yet synthesize new learning rules or modify its own verifier.

---

## 2. Official Confirmatory Verdicts (`H1a`–`H4b`)

| ID | Study | Hypothesis | Verdict | Decisive Evidence |
|---|---|---|---|---|
| **H1a** | E1 | 4-valued verifier v1.1.0 hardening, lazy isolation & expanded engine equivalence | **SUPPORTED** | Zero `fkc*` imports; `verifier.py` stdlib-only (`enum`, `json`); lazy import leaves `core`/`sk_engine` unloaded; `0` mismatches on `20,134` `RawSK_{<=7}` trees (`1,261` keys), `750` `U_ext` evals, and `500+500` derived-rule evals (`need_raw=True/False`); `17/17` controls exact (`3/3 REFUTED`, `10/10 INVALID_EVIDENCE`, `2/2 DIV_UNRESOLVED`, `2/2 DRW_WEAK`). |
| **H1b** | E1 | Separate read-only re-audit of frozen FKC-036 under v1.1.0 verifier | **SUPPORTED** | `fkc036/results/run.zip` SHA-256 intact; `1,072/1,072` E2 DAG nodes, `3,488/3,488` strict `d × d` laws (`0` K/S), `97/97` structural traces (live `lemma_db`+`lemma_sk` recheck: `64 weak_beta`, `33 beta_eta`), `95` NF `PROVED` + `2` NF `UNRESOLVED` (`0 REFUTED`), `588/588` E3 IPC lemmas `PROVED`. |
| **H2a** | E2 | Goal-free `SURVIVAL_RESET` beats `UNIFORM` & `NO_REUSE_LONG` | **NOT_SUPPORTED** | **10/11 criteria passed** (DAGs `0` bad, alloc spread `<= 1,135`, vs `UNIFORM` `u_hard` med `+6`, `p = 0.015625`; vs `NO_REUSE_LONG` med `+11`, `7/7 >= 4`, `p = 0.0078125`; untypable `13..19` on `7/7`; `unique_evals` `+1,298` med, `p = 0.0078125`). Missed **1 criterion**: `SURVIVAL_RESET - UNIFORM` `u_hard` diffs `[0, 10, 3, 4, 12, 6, 7]` reached `>= 4` on **5/7** seeds (threshold: `>= 6/7`). Official verdict retained strictly as `NOT_SUPPORTED`. |
| **H2b** | E2 | Goal-conditioning (`HINDSIGHT`) adds `u_hard` beyond goal-free `SURVIVAL` | **NOT_SUPPORTED** | Open test rejected decisively: reset diffs `[1, -1, -4, 1, -2, -2, 5]` (med `-1`, `mean -0.29`, `p = 0.703125`); retained diffs `[2, -9, 2, -4, -1, -4, -1]` (med `-1`, `mean -2.14`, `p = 0.890625`). Goal tables add ~5× policy wall time and ~5× checkpoint size without `u_hard` gain. |
| **H2c** | E2 | Cross-period policy retention (`decay=0.5`) improves expansion for both policies | **SUPPORTED** | **14/14 criteria passed** (`p = 0.0078125` on all 6 paired comparisons, `7/7` seeds positive): `SURVIVAL` `evals +2,224`, `beyond_SK7 +810`, `u5_a3 +8`, `u_hard +9` (`25 → 34`); `HINDSIGHT` `evals +1,593`, `beyond_SK7 +890`, `u5_a3 +15`, `u_hard +6` (`25 → 30`). |
| **H3a** | E3 | Extended 16-period expansion (1.2M allocs) & P8→P16 checkpoint continuation | **SUPPORTED** | **13/13 criteria passed**: bit-exact P8→P16 checkpoint parity on `3/3` policy modes; `0` bad DAGs; alloc spread `<= 1,141`; `2,011/2,011` P16 strict `d × d` laws `PROVED` (`0` K/S); `492 PROVED / 68 UNRESOLVED / 0 REFUTED` independent ground-sub audits; P16 Jaccard vs `NO_REUSE_LONG` `0.0455–0.0503` (`7/7 < 0.15`); `EXT16_SURVIVAL_RETAIN` beats `EXT16_UNIFORM` (med `+18`, `7/7 >= 6`, `p = 0.0078125`) and `EXT16_NO_REUSE_LONG` (med `+16`, `7/7 >= 6`, `p = 0.0078125`). |
| **H4a** | E4 | Sound online verified-law feedback activation inside ongoing expansion | **SUPPORTED** | **6/6 criteria passed**: `7/7` seeds saved `>= 20` `eval_demand` calls in both `LAW_FB_TOTAL_MATCHED` (`[35,39,46,22,57,29,67]`, total `295`) and `LAW_FB_EXEC_MATCHED_DIAG` (`[45,73,80,40,89,51,61]`, total `439`). `734/734` (`100%`) emitted `RewriteTrace`s independently `PROVED` (`504 weak_beta`, `230 beta_eta`), `0` NF `REFUTED`/`UNRESOLVED`. Total-budget gap vs `BASE_NO_LAW`: `16–848 <= 2,400`. |
| **H4b** | E4 | Online verified-law feedback net total-budget ROI at 8 periods | **NOT_SUPPORTED** | Honest negative ROI finding: `theory_allocs` (`46,156–55,375`, ~8% of 600k budget) vs estimated saved `exec_allocs` (`1,651–4,737`) gives **ROI `0.0306–0.0959`** (`0/7` seeds recouped). Charging `theory_allocs` reduced `u_hard` diffs `[2, -7, -7, -3, -1, -6, 0]` (med `-3`, `p = 0.96875`). |

---

## 3. Study E1 — Hardened 4-Valued Verifier & FKC-036 Re-Audit (`6.09 s`)

* **4-valued separation (`VerifyStatus`):** `PROVED`, `REFUTED` (semantic falsehood), `INVALID_EVIDENCE` (malformed/forged proof artifact), `UNRESOLVED` (resource bound: `max_steps`, `max_depth`, `max_ops=8_000_000`, recursion).
* **Structural fix discovered during smoke testing:** `db_normalize` previously bounded only beta steps (`max_steps`), allowing exponential AST duplication under `_db_subst`/`_db_shift` during random ground-substitution audits (30s+ hang). Adding `max_ops=8_000_000` (with explicit `max_ops=500_000` in `_indep_ground_sub_audit`) eliminated the hang (`3.2 s` for 7 seeds) while keeping all `3,488/3,488` FKC-036 laws `PROVED` (4 laws in `RAND_TOOL_MATCHED` required `>500k` ops, finishing in `0.11–0.51 s` each).
* **Sharper weak-equivalence classification on FKC-036:** Independent `classify_law_weak_vs_ext` agreed with `3,486/3,488` archived labels (`3,069 weak_beta`, `419 extensional_beta_eta`); the remaining `2` laws (`RAND_TOOL_MATCHED`, seed `36131`, `#232` and `#233`) were `weak_unresolved` under FKC-036's tighter `WEAK_NF_LIMITS` and now resolve cleanly to `weak_beta`.

---

## 4. Study E2 — Causal Decomposition of the Learning Principle (`188.54 s`, 8 periods, 600k `exec_allocs`)

Max per-seed `exec_allocs` spread across all 7 arms: **`1,135`** (range `685–1,135`, strictly `<= 2,400`).

### 4.1 Per-Arm Medians (`n = 7` seeds) & Full Cost Ledger

| Arm | `u_hard` (typ / untyp) | `u5_a3` | `beyond_SK7` | `bank` | `unique_evals` | `allocs/eval` | `abstain%` | `policy_weight_ops` | `policy_wall` (s) | `ckpt` (KB) | `total_wall` (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `UNIFORM` | 19 (8 / 11) | 27 | 1,777 | 2,095 | 5,145 | 116.46 | 9.27% | 0 | 0.00 | 429 | 0.84 |
| `SURVIVAL_RESET` | 25 (8 / 16) | 35 | 2,088 | 2,425 | 6,415 | 93.36 | 7.08% | 852,843 | 0.44 | 593 | 1.95 |
| **`SURVIVAL_RETAIN`** | **34 (17 / 17)** | **45** | **2,909** | **3,412** | **8,773** | **68.27** | **5.09%** | 1,152,955 | **0.67** | **953** | **2.55** |
| `HINDSIGHT_RESET` | 25 (12 / 12) | 31 | 2,162 | 2,502 | 6,673 | 89.74 | 6.88% | 855,701 | 1.48 | 1,351 | 3.30 |
| `HINDSIGHT_RETAIN` | 30 (14 / 17) | 45 | 3,082 | 3,595 | 8,319 | 71.98 | 5.25% | 1,087,003 | 3.38 | 4,782 | 5.99 |
| `NO_REUSE_LONG` (`H=17`) | 14 (6 / 8) | 31 | 7,426 | 8,685 | 18,617 | 32.16 | 1.80% | 0 | 0.00 | 1,799 | 6.26 |
| `RAND_TOOL` | 0 (0 / 0) | 7 | 1,092 | 1,339 | 3,043 | 197.04 | 14.72% | 0 | 0.00 | 538 | 1.16 |

**Core mechanistic insight (exploratory synthesis of E2):** The learning effect observed in FKC-036 hindsight was **not** driven by goal-conditioning (`H2b = NOT_SUPPORTED`). Goal-free normalization-survival reinforcement cuts abstains (`9.27% → 5.09%`) and `allocs/eval` (`116.46 → 68.27`, `-41.4%`), and **retaining that survival table across developmental periods** (`H2c = SUPPORTED`) compounds throughput (`5,145 → 8,773` evals, `+70.5%`) and `u_hard` (`19 → 34`, **+15 med**, observational `p = 0.0078125`, diffs `[3,20,9,15,23,15,16]`). By contrast, hindsight's 3 goal tables inflate `policy_wall_sec` **5.0×** (`3.38s` vs `0.67s`) and checkpoint size **5.0×** (`4,782 KB` vs `953 KB`) with zero `u_hard` benefit (`30` vs `34`).

### 4.2 Intrinsic Behavioral Taxonomy (E2 Medians, `EVALUATOR_ONLY`)

| Arm | `relevant` | `linear_bci` | `erasing` | `duplicating` | `permuting` | `higher_order` |
|---|---:|---:|---:|---:|---:|---:|
| `UNIFORM` | 0.807 | 0.149 | 0.193 | 0.788 | 0.157 | 0.992 |
| `SURVIVAL_RESET` | 0.824 | 0.212 | 0.176 | 0.720 | 0.153 | 0.993 |
| `SURVIVAL_RETAIN` | 0.792 | 0.155 | 0.208 | 0.787 | 0.196 | 0.995 |
| `HINDSIGHT_RESET` | 0.821 | 0.239 | 0.179 | 0.692 | 0.146 | 0.993 |
| `HINDSIGHT_RETAIN` | 0.811 | 0.156 | 0.189 | 0.793 | 0.212 | 0.995 |
| `NO_REUSE_LONG` | 0.615 | **0.030** | **0.385** | **0.935** | 0.395 | 0.998 |
| `RAND_TOOL` | 0.821 | **0.017** | 0.179 | **0.951** | 0.348 | 0.990 |

Compact-relevant tool extraction shifts the constructed algebra dramatically toward **linear/BCI (`5–8×`)** and **relevant** combinators compared to raw primitive search (`NO_REUSE_LONG`) and random tool extraction (`RAND_TOOL`), even though `NO_REUSE_LONG` evaluates `2.1×` more raw terms.

---

## 5. Study E3 — Extended 16-Period Expansion (`502.52 s`, 1.2M `exec_allocs`, live P8→P16 JSON reload)

Max per-seed `exec_allocs` spread: **`1,141 <= 2,400`**. All 3 tested policy modes (`EXT16_UNIFORM`, `EXT16_SURVIVAL_RETAIN`, `EXT16_HINDSIGHT_RETAIN`) achieved **bit-exact** uninterrupted vs P8-checkpoint-resumed equivalence on seed `37061` (clock-stripped final checkpoint SHA-256 and `policy_state_digest` exact match).

| Arm | P8 `u_hard` | P16 `u_hard` (typ/untyp) | P9–16 gain | P16 `u5_a3` | P8→P16 `beyond_SK7` | `evals` | `allocs/eval` | `depth` (max/mean) | `leaves` (med/max) | `push` Gini / H | `ckpt16` (KB) | `wall` (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `EXT16_UNIFORM` | 19 | 25 (11/13) | +3 | 33 | 1,777 → 3,529 | 10,443 | 114.80 | 3 / 1.00 | 8 / 21 | 0.2037 / 0.9801 | 851 | 1.52 |
| **`EXT16_SURVIVAL_RETAIN`** | **34** | **40 (18/22)** | **+5** | 55 | 2,909 → 5,043 | 17,185 | 69.78 | 3 / 1.03 | 8 / 17 | 0.3393 / 0.9486 | 1,547 | 4.15 |
| `EXT16_HINDSIGHT_RETAIN` | 30 | 38 (16/23) | +6 | **59** | 3,082 → 5,532 | 16,879 | 71.03 | 3 / 1.03 | 8 / 17 | 0.3496 / 0.9453 | 6,230 | 14.28 |
| `EXT16_NO_REUSE_LONG` | 14 | 24 (10/14) | +10 | 43 | 7,426 → 11,681 | 30,687 | 39.07 | 0 / 0.00 | 1 / 1 | — | 2,900 | 32.34 |

* **Per-period trajectory & honest deceleration observation:** Median `EXT16_SURVIVAL_RETAIN` `u_hard` climbs rapidly in P1–P8 (`[0, 18, 21, 26, 29, 30, 32, 34]`), continues climbing in P9–P14 (`[36, 37, 37, 37, 39, 40]`), and **plateaus on P14–P16** (`[40, 40, 40]`) after tool promotion ends at P12 — while `beyond_SK7` keeps growing linearly (~`267`/period, `2,909 → 5,043`). By contrast `EXT16_NO_REUSE_LONG` gains `+10` `u_hard` in P9–P16 (`14 → 24`).
* **Exploratory comparison (`EXT16_HINDSIGHT_RETAIN` vs `EXT16_SURVIVAL_RETAIN`):** `u_hard` diffs `[7, -4, 5, -4, 2, -10, -2]` (med `-2`, `p = 0.6015625`); `HINDSIGHT_RETAIN` uses **4.0×** checkpoint bytes (`6,230` vs `1,547 KB`) and **3.4×** wall time (`14.28s` vs `4.15s`), with slightly higher median `u5_a3` (`59` vs `55`) and `beyond_SK7` (`5,532` vs `5,043`).
* **Cross-policy corpus divergence (P16 `beyond_SK7` median Jaccard):** `SURVIVAL_RETAIN` vs `NO_REUSE_LONG` = **`0.0487`** (per-seed `[0.0488, 0.0474, 0.0503, 0.0487, 0.0455, 0.0493, 0.0484]`, `7/7 < 0.15`); `UNIFORM` vs `NO_REUSE_LONG` = `0.0296`; `SURVIVAL_RETAIN` vs `HINDSIGHT_RETAIN` = `0.1905`; `UNIFORM` vs `SURVIVAL_RETAIN` = `0.1665`.
* **Strict `d × d` equational laws (P8 → P16, all 7 seeds summed):**
  * `EXT16_UNIFORM`: `t_min` `495 → 877` (`472 weak_beta`, `405 extensional_beta_eta`, `0 unresolved`, `0 K/S`, `58` ≥2-var / `7` 3-var non-degenerate). Independent verifier ground-sub audit (P16, `280` samples): `241 PROVED`, `39 UNRESOLVED`, `0 REFUTED`, `0 INVALID_EVIDENCE`.
  * `EXT16_SURVIVAL_RETAIN`: `t_min` `576 → 1,134` (`709 weak_beta`, `425 extensional_beta_eta`, `0 unresolved`, `0 K/S`, `92` ≥2-var / `7` 3-var non-degenerate). Independent verifier ground-sub audit (P16, `280` samples): `251 PROVED`, `29 UNRESOLVED`, `0 REFUTED`, `0 INVALID_EVIDENCE`.
  * *Nuance:* `ge2var_non_degen` is identical between P8 and P16 because `max_tools_2var = 16` and `max_tools_3var = 10` scan the first 16/10 promoted tools, which are already fixed before P8.

### 5.1 Representative Preserved Knowledge Catalog (`EXT16_SURVIVAL_RETAIN`, seed `37061`)

Of 36 promoted tools, only **8** appear in `CLASSIC_REF_MAP`, **15** lie outside `RawSK_{<=7}`, and **16** are **simply untypable**. Note: canonical `key` values below are authoritative; `lambda_nf` display strings in `e3.json` have a pretty-printer shadowing bug (`m7`), so the mathematical $\lambda$-terms below are decoded directly from `key`.

* **Selected promoted combinators:** `L0` (`eid=30`, `key=[1,[0,["L",1,0]]]`, $\lambda x_0.\ x_0(\lambda x_1.\ x_0)$, untypable, `push=2557`), `L1` (`O`, `eid=13`, `par=339`), `L3` (`W`, `eid=53`, `par=311`), `L5` (`B`, `eid=29`, `par=404`), `L8` (`M`, `eid=197`, untypable, `d=1`), `L10` (`T`, `eid=950`, `d=1`, `par=267`), `L11` (`M3`, `eid=144`, untypable, `d=1`).
* **Non-panel high-reuse hubs (outside `RawSK_{<=7}` and `U_hard`):**
  * `eid=1688` (P3, `dl=6`, `12` leaves, depth `2`, **265 DAG parent uses**, linear BCI): `key=[2,[1,["L",1,0]]]` = $\lambda x_0 x_1.\ x_1(\lambda x_2.\ x_0)$.
  * `eid=2463` (P5, `dl=7`, `15` leaves, depth `3`, **133 DAG parent uses**, linear BCI): `key=[2,[1,["L",2,0]]]` = $\lambda x_0 x_1.\ x_1(\lambda x_2 x_3.\ x_0)$.
  * `eid=1564` (P3, `dl=7`, `14` leaves, depth `2`, `23` uses, untypable): `key=[1,[0,["L",1,[1,1]]]]` = $\lambda x_0.\ x_0(\lambda x_1.\ x_1 x_1)$.
* **Selected verified P16 strict `d × d` laws:**
  * `[extensional_beta_eta, 3-var]` `((L5 ((L5 x0) x1)) x2) -> ((L5 x0) ((L5 x1) x2))` — associativity of composition `B`.
  * `[extensional_beta_eta, 2-var]` `(L9 ((L10 x0) x1)) -> ((L6 x1) x0)` — 3-tool cross-identity connecting `L9`, `T`, `L6`.
  * `[weak_beta, 2-var]` `((L10 x0) (L_k x1)) -> ((L_k x1) x0)` (`k = 0..7`) — reverse-application `T` commutation schema.

---

## 6. Study E4 — Online Verified-Law Feedback & Secondary Transfer (`86.83 s`)

### 6.1 E4a: Online Verified-Law Feedback (8 periods, 600k budget, `law_refresh_periods = [2, 4, 6]`)

| Arm | `u_hard` (per-seed / med) | `exec_allocs` med | `theory_allocs` med | `total_allocs` med | `evals` med | `hits` med | `evals_saved` (per-seed / med) | Traces `PROVED` (`weak`/`eta`) |
|---|---|---:|---:|---:|---:|---:|---|---:|
| `BASE_NO_LAW` | `[25,39,31,35,38,34,30]` / **34** | 599,001 | 0 | 599,001 | 8,773 | 0 | `[0,0,0,0,0,0,0]` / 0 | 0 |
| `LAW_FB_TOTAL_MATCHED` | `[27,32,24,32,37,28,30]` / **30** | 550,255 | 48,556 | 598,844 | 7,989 | 65 | `[35,39,46,22,57,29,67]` / **39** | **295** (`202`/`93`) |
| `LAW_FB_EXEC_MATCHED_DIAG` | `[27,39,27,35,40,34,32]` / **34** | 599,413 | 47,719 | 646,578 | 8,879 | 89 | `[45,73,80,40,89,51,61]` / **61** | **439** (`302`/`137`) |

* **Per-seed ROI (`LAW_FB_TOTAL_MATCHED`):** `base_ape = 63.0–75.0`, `tm_theory_allocs = 46,156–55,375`, `tm_est_saved_allocs = 1,651–4,737`, **`ROI = 0.0306–0.0959`** (median `0.0512`, `0/7` recouped). Even when `theory_allocs` is un-charged (`EXEC_MATCHED_DIAG`), `u_hard` is flat (`diffs=[2,0,-4,0,2,0,2]`, med `0`, `p = 0.50`). Thus online law short-circuiting is **100% mathematically sound** (`H4a = SUPPORTED`, independently verified at bank level for `734/734` records by the blind reviewer), but **batch equational discovery costs ~10–30× more than 8-period online cache-hit savings** (`H4b = NOT_SUPPORTED`).

### 6.2 E4b: Secondary External Solver Transfer Diagnostic (`200k allocs`, zero parent policy, observational)

| Condition | `K` tools | Horizon | Solver Policy | `new_u_hard` (per-seed / med) | `tot_u_hard` med | `new_u5_a3` med | `new_beyond_SK7` med | `evals` med | `allocs/eval` med |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `COMPACT_6_H9_UNIFORM` | 6 (min-DL) | 9 | `uniform` | `[4,11,6,11,7,5,7]` / **7** | 7 | 7 | 596 | 2,270 | 87.6 |
| `COMPACT_8_H9_UNIFORM` | 8 (min-DL) | 9 | `uniform` | `[8,6,9,8,6,5,7]` / **7** | 8 | 8 | 456 | 2,156 | 92.6 |
| `ALL_28_H7_UNIFORM` | 28 | 7 | `uniform` | `[4,8,3,2,7,5,5]` / **5** | 7 | 4 | 256 | 1,780 | 112.3 |
| **`ALL_28_H9_SURVIVAL`** | **28** | **9** | **`survival` (fresh)** | **`[8,13,8,9,12,9,10]` / 9** | **12** | **11** | 369 | 2,501 | 79.6 |
| `RAND_28_H7_UNIFORM` | 28 (`RAND_TOOL`) | 7 | `uniform` | `[0,0,0,0,0,0,0]` / **0** | 0 | 1 | 73 | 651 | 306.6 |
| `PRIM_ONLY_H15_UNIFORM` | 0 | 15 | `uniform` | `[6,6,6,6,6,6,7]` / **6** | 6 | 22 | 2,252 | 7,945 | 25.0 |

* Explains the FKC-036 `H2c` negative transfer finding (`ALL_28_H7_UNIFORM` med `5` < `PRIM_ONLY_H15_UNIFORM` med `6`): naive uniform sampling over 28 deep tools pays `4.5×` higher `allocs/eval` (`112.3` vs `25.0`). Both compact smallest-DL subsets (`med 7`) and pairing all 28 tools with a **fresh** online survival solver (`ALL_28_H9_SURVIVAL`, `med 9`, **+5 vs `ALL_28_H7_UNIFORM`** `p = 0.0078125`, **+3 vs `PRIM_ONLY_H15_UNIFORM`** `p = 0.0078125`, `7/7` positive) overcome that penalty (caveat `D8`: horizon `H=9` vs `H=7` is varied alongside policy).

---

## 7. Independent Audit, Replay & Prior-Phase Regressions

* **FKC-037 formal audit totals (`fkc037.verify` PASS in `25.78 s`):** `10,573` DAG nodes (`E2`: `2,045` prom + `2,627` uh; `E3`: `1,219` prom + `2,126` uh; `E4`: `982` prom + `1,574` uh), `3,082` E3 strict `d × d` laws (`1,071` P8 + `2,011` P16), `734` E4 online traces (`295` TM + `439` EM), **0 bad / 0 K,S violations / 0 semantic refutations**.
* **Smoke replay (`--scale 0.05 --replay`):** clock-stripped byte-identical parity confirmed on `e1.json`–`e4.json`.
* **Prior-phase regressions (all read-only, zero edits to `fkc001`–`fkc036`):**
  * `fkc036.verify` on extracted **`a6c0866` snapshot**: **`PASS`** (`29.82 s`, `CLEAN_EXACT`, `6/6` verdicts `3 SUPPORTED / 3 NOT_SUPPORTED`).
  * `fkc036.verify` on **live v1.1.0 tree**: expected `rc=1` (`ValueError: too many values to unpack (expected 3)`) due to intentional 3-tuple → 4-tuple verifier upgrade (see `D6`).
  * `fkc035.verify`: `rc=1` (`E3c simplification semantic failures: 2` — pre-existing known diverging pair, preserved untouched).
  * `fkc034.verify` through `fkc028.verify`: **7/7 `PASS`**.
  * `pytest fkc002 -q`: **`18 passed`** (`6.52 s`).

---

## 8. Checksums (`fkc037/results/SHA256SUMS`)

```text
aef5fcd4fa7fc2ad95e2e583de836379b4a440bc23df09bf4eb0cad6ce53ae2c  run.zip
7d94bb0f2973a4aa03d8981e1f9dd96a3b4a30eed3176662320e583daacb4032  summary.json
```
