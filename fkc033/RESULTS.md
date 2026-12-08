# FKC-033: Knowledge Organization and Developmental Capability — Results

- **Date:** `2026-12-08 KST`
- **Branch:** `research/protomind-fkc-033-knowledge-organization` (descended from preserved FKC-032 commit `5a0e42b858083ed9d8354eb318fd6df7b2fba549`)
- **Prospective registration commit (before code):** `488f95fc23955e1e4c5fe4d24926816c82135730`
- **Frozen implementation commit (before confirmatory run):** `b18342d0f4ee4618f219d0196acc4a8ce0eeb60c` (`code_or_registry_dirty: false`)
- **Archive:** `results/run.zip` (`122,791` bytes, SHA-256 `03e7be3655551d71afe9345382af69170bae8922c510f411cd4f90a246dbf7b4`) and `results/summary.json` (`20,649` bytes, SHA-256 `0418b668ba480557c9660753a6265d1e9b026cb60e0db3c326dfdc6180046eb8`)
- **Foundation & compute:** Pure `{S, K}` combinatory logic, normal-order demand-driven symbolic reduction (de Bruijn levels, re-exported from audited `fkc031.sk_core`), CPU only (`0` GPU, `0` gradient), total confirmatory wall time `476.46 s` (`7m 59s` task wall), `6 × 300,000 = 1,800,000` strict pre-attempt hard-cap allocations (`+300,000` per isolated frozen probe; `2,100,000` extended `PRIM_BFS` / `E3c` W7), interleaved `2.0 s` wall-clock matching (`8 × 0.25 s` Latin-rotated slices), paired confirmatory seeds `[33107, 33113, 33119, 33149, 33151]` (pilot seed `33001` excluded).
- **Independent blind review:** **PASS_WITH_DISCLOSURES** (`0` P0, `0` P1, `7` P2 disclosures including one non-verdict-flipping code defect `P2-3`, `9` P3 notes — see `REVIEW_RECORD.md`).
- **Prior phases:** `FKC-001` through `FKC-032` strictly untouched (`git diff --stat 5a0e42b HEAD` covers only `fkc033/`). All prior frozen verdicts, P2 disclosures, P3 notes, and exploratory records remain unmodified.

---

## 1. Frozen confirmatory verdicts (10 hypotheses: 8 SUPPORTED, 2 NOT_SUPPORTED, 0 UNINFORMATIVE)

All verdicts below are frozen exactly as pre-registered and independently recomputed from raw `e1.json`, `e2.json`, and `e3.json` by both `fkc033.verify` and `fkc033-blind-review`. Seed order throughout is `[33107, 33113, 33119, 33149, 33151]`. **See `P2-6`:** eight hypotheses share the same five `BOUNDED_DL_COMPACT` runs, so `8 SUPPORTED` is a single coherent family of tests, not eight independent experiments.

| ID | Study | Hypothesis | Verdict | Per-seed primary evidence | Key margin / P2 disclosure |
| --- | --- | --- | --- | --- | --- |
| `H1a` | E1a | `adaptive_compact_beats_unbounded_and_static` | **SUPPORTED** | `BOUNDED_DL_COMPACT` `u_hard_gen`/`adm` `[55,52,51,50,51]` (med `51`), `u5_a4_gen` `[133,132,128,121,127]` (med `128`), peak eff. retention `[22712,21955,21062,22622,19284]` vs `UNBOUNDED_LAZY_EXEC` (`u_hard` `[33,32,32,33,32]`, `u5` `[65,62,64,65,63]`, peak `[111891,108983,109563,111305,110537]`) and `BOUNDED_STATIC_SMALL` (`u_hard_gen` `[34,30,25,34,26]`, `adm` `[7,6,10,7,5]`, `u5` `[57,55,54,57,54]`). | Gains: `+19` med `u_hard_gen/adm` & `2.02×` `u5` vs lazy; `+22`/`+46` & `2.35×` vs static; `−79.68%` to `−82.55%` peak memory vs lazy (threshold `>= 60%`). **See `P2-3`, `P2-4`, `P2-6`.** |
| `H1b` | E1a | `exceeds_throughput_at_matched_attempts` | **SUPPORTED** | At paired `EXEC_PRIMSIZE` final attempts `[41075,40711,43132,41191,40567]`, `BOUNDED_DL_COMPACT` `u_hard_adm` `[46,42,44,43,43]` vs `EXEC_PRIMSIZE` `[33,33,34,33,33]`. | Paired gains `[+13,+9,+10,+10,+10]`, med `+10` (`5/5`, threshold `>= +6`). **See `P2-3`, `P2-4`.** |
| `H1c` | E1a | `contextual_retention_beats_static_roles_of_dl` | **SUPPORTED** | `BOUNDED_DL_COMPACT` (`u_hard_adm` med `51`, `rel_ge6_gen` `[667,666,660,660,680]`) vs `SCHED_DL_UNBOUNDED` (`[6,6,6,6,6]`, `[2,2,2,2,2]`) and `FIXED_DL11_UNBOUNDED` (`[28,27,28,28,28]`, `[104,91,107,104,108]`). | Vs `SCHED_DL`: med `+45`, `333.0×`. Vs `FIXED_DL11`: med `+23`, `6.35×`. **See `P2-5`:** exploratory twin `FIXED_DL12` narrows `u_hard_adm` to med `50` (diff `[4,2,0,7,8]`, med `+4`) and `rel_ge6_gen` to med `351` (`1.88×`). |
| `H1d` | E1a/E1b | `literal_compact_generalizes_and_wall_beats_literal` | **SUPPORTED** | (i) 1.8M allocs: `LITERAL_DL_COMPACT` `[46,44,44,44,44]` vs `LITERAL_PRIMSIZE` `[29,29,29,29,29]`. (ii) 2.0 s wall: `LITERAL_DL_COMPACT` `[44,40,38,40,37]` and `BOUNDED_DL_COMPACT` `[40,37,33,37,34]` vs `LITERAL_PRIMSIZE` `[23,22,20,22,22]`. | (i) Med `+15` (`>= +8`). (ii) Both pass (`LITERAL_DL_COMPACT` med `+18`, zero wall overrun `2.000–2.002 s`; `BOUNDED_DL_COMPACT` med `+15`). |
| `H2a` | E2a | `evicted_high_dl_stepping_stones_feed_uhard` | **SUPPORTED** | `BOUNDED_DL_COMPACT` `u_hard_adm` with `>= 1` evicted proper ancestor having `dl > 11`: `[52/55, 49/52, 48/51, 47/50, 51/51]` = `[0.945, 0.942, 0.941, 0.940, 1.000]` (med `0.942`). | Exceeds `0.35` in `5/5`. **See `P2-2`:** whole-DAG base rate on seed `33107` is `92.2%` (`7,916/8,586` of all admitted keys); observational provenance, not counterfactual necessity. |
| `H2b` | E2a | `dual_tier_recovers_deep_reach_while_beating_unbounded_uhard` | **NOT_SUPPORTED** | `BOUNDED_DUAL_TIER` (`1500+500`): `rel_ge8_gen` `[266,261,263,271,266]` (vs `DL_COMPACT` `[322,317,313,318,328]`), `rel_ge6_ret` `[4,7,9,4,2]`, `u_hard_adm` `[59,66,55,58,62]` (vs lazy `[33,32,32,33,32]`). | `u_hard_adm` leg passes (`+26` med, exploratory high), but **both** deep-reach legs fail: `rel_ge8_gen` diff `[−56,−56,−50,−47,−62]` (`0/5`, need `>= +40`) and `rel_ge6_ret` med `4` (`< 100`). High churn (`19,733` med evictions, `5,045` reconstructions). |
| `H2c` | E2b | `compact_lineage_ban_hurts_more_than_bloat_lineage_ban` | **SUPPORTED** | `R_COMPACT` `SUBTREE_BAN` `u_hard` drops `[0,0,−2,0,0]` (med `0`) vs `R_BLOAT` drops `[−5,−10,−4,−9,−8]` (med `−8`). | Diff `[+5,+10,+2,+9,+8]`, med `+8` (`>= +5`, `5/5`). **See `P2-1` (critical direction disclosure):** `R_COMPACT` ban did **not** hurt; `R_BLOAT` ban **helped** (`+4..+10` `U_hard`), and disjoint controls hurt more than both subtree bans. |
| `H3a` | E3a | `organized_bank_dd_beats_unbounded_and_static` | **SUPPORTED** | Strict `d×d` (zero `K`/`S`, shared union seen ~`29.5k–30.4k`, `<= 300k` allocs): `BOUNDED_DL_COMPACT` `new_bsk7` `[50,56,51,51,48]` (med `51`) vs `UNBOUNDED_LAZY_EXEC` `[2,1,0,0,1]` (med `1`) and `BOUNDED_STATIC_SMALL` `[1,5,4,6,11]` (med `5`). | Vs lazy: med `+50`, `56.0×` (`2` zero-hit seeds → `inf`). Vs static: med `+46`, `11.2×` (need `>= 3.0×`, `>= +20`). **See `P2-3`, `P2-4`, `P2-6`.** |
| `H3b` | E3a | `organized_bank_dd_beats_per_attempt_quality` | **SUPPORTED** | Per-attempt `bsk7 / attempts`: `BOUNDED_DL_COMPACT` `[0.00714, 0.00960, 0.00813, 0.00802, 0.00831]` (med `0.00813`) vs `UNBOUNDED_LAZY_EXEC` `[0.00210, 0.00129, 0.0, 0.0, 0.00108]` (med `0.00108`). | `5/5`, med ratio `7.72×` (threshold `>= 1.50×`). Note: derived from same `E3a` probe as `H3a` (**`P2-6`**). |
| `H3c` | E3b | `stage2_dd_transfer_within_organized_bank` | **NOT_SUPPORTED** | Utilization gate `[0.569, 0.598, 0.439, 0.615, 0.455]` (min `0.439 >= 0.15`, **PASSED**). `new_bsk7`: `FULL` `[47,53,46,44,51]` (med `47`) vs `EARLY` `[39,75,68,58,55]` (med `58`). | Genuine negative under fair utilization: `1/5` wins, med ratio `0.759×`, med diff `−14`. Both control twins agree (`LITERAL` med `34` vs `56`, `DUAL_TIER` med `26` vs `41`). |

---

## 2. Unbiased evaluation universe & Theorem T3 (`EVALUATOR_ONLY`)

- **Panels (never read by any autonomous learner):** `U_core = 267`, `U_ext = 375`, `RawSK_{<=7} = 1,261` distinct canonical behaviors (`20,134` trees, `82` abstains: `68` arity, `8` visits, `5` allocs, `1` steps), `U_hard = U_ext \ RawSK_{<=7} = 350`, `U5_a3 = 2,459`, `U5_a4 = 5,639`, `U5_a4_dl_ge12 = 5,210` (`92.39%` of `U5_a4`).
- **Theorem `T3` (`0` violations across panels and all `5` seeds):**
  1. For every proper combinator with arity `a >= 1` and `L` leaf occurrences, `canon_size = 2L − 1` and `dl = a + 2L − 1` (`0` formula violations). All `350` `U_hard` entries have `dl <= 11` (`dl` 6:`1`, 7:`6`, 8:`14`, 9:`61`, 10:`161`, 11:`107`); `0` `U5_a4` entries with `a >= 3` have `dl < 12` (`dl` 10:`14`, 11:`415`, 12:`2,030`, 13:`3,180`); exact theoretical minima `min dl(rel_proper_ge6) = 12` and `min dl(rel_proper_ge8) = 16`.
  2. Self-annealing threshold monotonicity: `0` `dl_max` increases after reaching `K_cap = 2,000` in both `BOUNDED_DL_COMPACT` and `LITERAL_DL_COMPACT` (`5/5` seeds).
  3. Retention exclusion: whenever W6 `dl_max <= 11` (`BOUNDED_DL_COMPACT`, `5/5` seeds), `rel_proper_ge6_ret == 0` despite generating `660–680` and admitting `327–343` earlier (`0` violations).
- **Per-window annealing trajectory (median W1 → W6):**
  - `BOUNDED_DL_COMPACT`: `dl_max` `[19, 13, 12, 12, 11, 11]`, `dl_med` `[15.0, 11.0, 11.0, 11.0, 10.0, 10.0]`.
  - `LITERAL_DL_COMPACT`: `dl_max` `[25, 18, 13, 13, 12, 12]`, `dl_med` `[16.0, 14.0, 11.0, 11.0, 11.0, 11.0]`.

---

## 3. E1a & E2a three-tier discovery (`gen / adm / ret`) and lifecycle cost ledger (medians over 5 seeds, `<= 1.8M` allocs)

| Arm | Study | `U_hard` (g/a/r) | `U5_a4` (g/a) | `U5_dl>=12` g | `bsk7` (g/a) | `rel>=6` (g/a/r) | `rel>=8` (g/r) | W6 `dl_max` | Attempts | Peak eff. nodes | Tomb. | Evict | Recon | `lambda_depth` abs | Wall (s) |
| --- | --- | --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `PRIM_BFS` (1 run) | E1a | `12/—/—` | `36/—` | — | `397/—` | `261/—/—` | `168/—` | — | `102,982` | — | — | `0` | `0` | — | — |
| `LITERAL_PRIMSIZE` | E1a | `29/29/29` | `54/54` | `30` | `616/616` | `373/373/373` | `238/238` | `1022` | `28,107` | `17,028` | `0` | `0` | `0` | `0–1` | `3.30` |
| `EXEC_PRIMSIZE` | E1a | `33/33/33` | `65/65` | `36` | `1299/1299` | `648/648/648` | `465/465` | `971` | `41,075` | `384,788` | `0` | `0` | `0` | `1` | `5.48` |
| `UNBOUNDED_LAZY_EXEC` | E1a | `32/32/32` | `64/64` | `36` | `1253/1253` | `621/621/621` | `447/447` | `971` | `35,799` | `110,537` | `0` | `0` | `0` | `0–1` | `5.30` |
| `BOUNDED_STATIC_SMALL` | E1a | `30/7/7` | `55/28` | `31` | `798/71` | `473/131/131` | `308/69` | `791` | `36,027` | `37,610` | `0` | `0` | `0` | `1–2` | `4.54` |
| `SCHED_DL_UNBOUNDED` | E1a | `6/6/6` | `14/14` | `2` | `216/216` | `2/2/2` | `0/0` | `51` | `56,045` | `16,359` | `0` | `0` | `0` | `0` | `2.45` |
| `FIXED_DL11_UNBOUNDED` | E1a | `28/28/28` | `54/21` | `33` | `1145/485` | `104/0/0` | `37/0` | `11` | `156,965` | `28,788` | `0` | `0` | `0` | `0` | `5.62` |
| `FIXED_DL12_UNBOUNDED`\* | E1a | `50/50/50` | `105/92` | `45` | `1498/691` | `351/13/13` | `94/0` | `12` | `82,203` | `34,972` | `0` | `0` | `0` | `22–27` | `4.55` |
| `BOUNDED_DL_COMPACT` | E1a | `51/51/49` | `128/114` | `66` | `1868/1277` | `666/328/0` | `318/0` | `11` | `77,357` | `21,955` | `2` | `6,568` | `201` | `33–180` | `4.61` |
| `LITERAL_DL_COMPACT` | E1a | `44/44/44` | `103/102` | `59` | `1542/1097` | `602/328/0` | `289/0` | `12` | `50,730` | `4,450` | `424` | `5,527` | `141` | `2–8` | `3.45` |
| `BOUNDED_DUAL_TIER` | E2a | `59/59/53` | `132/132` | `64` | `1796/1796` | `592/592/4` | `266/1` | `214` | `77,428` | `18,709` | `10` | `19,733` | `5,045` | `120–250` | `4.90` |
| `BOUNDED_BACKBONE_TENURED` | E2a | `28/28/2` | `55/55` | `33` | `882/882` | `493/493/125` | `336/73` | `956` | `40,032` | `28,147` | `0` | `12,919` | `1,688` | `1–2` | `5.49` |
| `BOUNDED_FIFO_RECENT` | E2a | `19/19/5` | `40/40` | `29` | `1400/1400` | `633/633/170` | `500/132` | `859` | `32,197` | `27,519` | `10,542` | `16,960` | `9,145` | `235–817` | `4.47` |
| `BOUNDED_RANDOM_EVICT` | E2a | `23/23/4` | `52/52` | `30` | `836/836` | `460/460/94` | `326/67` | `971` | `25,917` | `45,013` | `2,004` | `10,962` | `3,072` | `871–2097` | `5.61` |

\* `FIXED_DL12_UNBOUNDED` is a registered exploratory diagnostic twin excluded from confirmatory thresholds. `BOUNDED_DUAL_TIER`'s high `U_hard` (`[59,66,55,58,62]`, med `59`) is strictly noted as an exploratory observation inside `H2b = NOT_SUPPORTED`. Note **`P2-3`:** `lambda_depth` abstains in compiled evicting arms (`BOUNDED_RANDOM_EVICT` `3.21–8.06%`, `BOUNDED_FIFO_RECENT` `0.73–2.58%`, `BOUNDED_DUAL_TIER` `0.16–0.31%`, `BOUNDED_DL_COMPACT` `0.04–0.23%`) reflect dangling under-applied `("D", v)` references after `rules[victim] = None` (zero unsound keys; see `REVIEW_RECORD.md`).

- **Seed-0 proof DAG replays (independent normal-order replay):** `EXEC_PRIMSIZE` `110` nodes (`va=1621`), `LITERAL_PRIMSIZE` `106` (`va=1582`), `BOUNDED_DL_COMPACT` `151` (`va=1402`), `LITERAL_DL_COMPACT` `136` (`va=1277`) — all `OK`.
- **E1b interleaved `2.0 s` wall-clock matching (`8 × 0.25 s` Latin-rotated):**
  - `LITERAL_DL_COMPACT`: `wall` `[2.001, 2.002, 2.001, 2.000, 2.001] s`, `u_hard_adm` `[44, 40, 38, 40, 37]` (med `40`), `att` med `30,927`.
  - `BOUNDED_DL_COMPACT`: `wall` `[2.000, 2.533, 2.001, 2.000, 2.353] s`, `u_hard_adm` `[40, 37, 33, 37, 34]` (med `37`), `att` med `27,249`.
  - `LITERAL_PRIMSIZE`: `wall` `[2.003, 2.003, 2.356, 2.006, 2.002] s`, `u_hard_adm` `[23, 22, 20, 22, 22]` (med `22`), `att` med `19,869`.
  - `EXEC_PRIMSIZE`: `wall` `[2.507, 2.004, 2.001, 2.412, 2.004] s`, `u_hard_adm` `[23, 22, 20, 22, 22]` (med `22`), `att` med `18,109`.
  - `PRIM_BFS` (`2.003 s`): `u_hard_gen = 2`, `bsk7_gen = 315`, `attempts = 66,525`.

---

## 4. E2a provenance & E2b strictly W1-observable disjoint knockouts (`EVALUATOR_ONLY`)

- **E2a stepping-stone provenance:** `BOUNDED_DL_COMPACT` W6 `dl_max = 11` (`5/5`): `u_hard_adm` high-`dl` evicted ancestor fraction `[0.945, 0.942, 0.941, 0.940, 1.000]` (direct evicted high-`dl` parents: `[26, 23, 24, 22, 23]`); `u5_a4` `[0.958, 0.958, 0.956, 0.955, 0.974]`. `LITERAL_DL_COMPACT` W6 `dl_max = 12`: `u_hard_adm` `[0.761, 0.705, 0.750, 0.705, 0.864]`. **See `P2-2`:** on seed `33107`, `92.2%` (`7,916/8,586`) of *all* admitted entries satisfy the same condition.
- **E2a `BOUNDED_BACKBONE_TENURED` victim diagnostics (`P2-7`):** `bb_fallback_evictions = 0` (`5/5`), `bb_victim_min_age = 500` (`5/5`, exact grace window), `bb_victim_mean_age` `[503.68, 748.56, 563.31, 677.14, 500.00]`, **`bb_victim_nonzero_lc = 0` (`5/5`)** out of `11,347–14,466` evictions — functions as delayed FIFO rather than true backbone protection.
- **E2b disjoint lineage knockouts (`overlap == 0` in `5/5` seeds, no fallback threshold used, `5` qualifying `pl=3` roots per seed):**
  - `R_BLOAT` (canonical `[[[0,1],2],[[1,[0,1]],2]]`, `dl=16`, `sig=0101`, W1 subtree `[1262,1219,1156,1194,1129]`, med `dl=31.0`): `SUBTREE_BAN` `u_hard_drop` **`[−5, −10, −4, −9, −8]`** (skip med `11,509`, attempt-matched `[−3, None, −2, −9, −8]`, late `U_hard` attr/rec `[(2,2),(1,1),(2,2),(2,1),(1,1)]`); `DISJOINT_HIST_CTRL` drops **`[4, −4, 4, −2, 5]`** (skip med `8,864`).
  - `R_COMPACT` (canonical `[0,1]`, `arity=3`, `dl=6`, `sig=1000`, W1 subtree `[537,501,534,561,504]`, med `dl=15.0`): `SUBTREE_BAN` `u_hard_drop` **`[0, 0, −2, 0, 0]`** (skip med `4,727`, attempt-matched all `None`, attr/rec `[(1,1),(1,1),(1,1),(0,0),(1,1)]`); `DISJOINT_HIST_CTRL` drops **`[3, 3, 2, −10, 3]`** (skip med `4,726`).
  - **Interpretation (`P2-1`):** `H2c` (`drop_compact > drop_bloat`) passes solely because deleting the bloated `R_BLOAT` subtree *raised* `U_hard` by `+4..+10`, while deleting `R_COMPACT` was neutral (`0` drop in `4/5` seeds, `−2` in `1/5`).

---

## 5. E3 strict `derived × derived` probes (`0` `K`/`S` pairs) & diagnostics

- **E3a shared union-history probe (`<= 300k` allocs; union sizes `[30385, 30203, 29530, 29453, 30309]`):**

| Arm | `new_bsk7` (5 seeds) | Attempts (5 seeds) | Med `bsk7 / att` | First-800-att `bsk7` | `new_u_hard` | `new_rel>=6` | `new_rel>=8` |
| --- | --- | --- | ---: | --- | --- | --- | --- |
| `BOUNDED_DL_COMPACT` | `[50,56,51,51,48]` | `[7001,5832,6271,6359,5778]` | `0.00813` | `[7,12,5,5,7]` | `[0,0,2,1,0]` | `[9,12,5,7,6]` | `[0,5,3,5,5]` |
| `LITERAL_DL_COMPACT` | `[24,25,19,30,25]` | `[3368,3200,2919,3521,3277]` | `0.00763` | `[6,3,7,10,9]` | `[0,0,0,1,1]` | `[9,5,2,5,2]` | `[6,3,2,1,2]` |
| `BOUNDED_DUAL_TIER` | `[24,33,23,52,42]` | `[2932,4129,3766,4669,4850]` | `0.00819` | `[7,8,4,7,5]` | `[0,1,0,1,0]` | `[2,5,1,8,6]` | `[0,4,1,5,4]` |
| `BOUNDED_STATIC_SMALL` | `[1,5,4,6,11]` | `[1033,977,892,1018,1052]` | `0.00512` | `[0,3,3,6,10]` | `[0,0,0,0,0]` | `[1,4,2,4,7]` | `[1,4,2,3,6]` |
| `UNBOUNDED_LAZY_EXEC` | `[2,1,0,0,1]` | `[951,775,876,884,930]` | `0.00108` | `[2,None,0,0,1]` | `[0,0,0,0,0]` | `[2,1,0,0,1]` | `[1,1,0,0,1]` |
| `EXEC_PRIMSIZE` | `[3,4,5,4,4]` | `[901,841,941,895,914]` | `0.00447` | `[3,4,3,4,4]` | `[0,0,0,0,0]` | `[2,2,3,3,2]` | `[2,2,3,3,2]` |

- **E3b within-bank Stage-2 split probe (own full W1–W6 history excluded; `0` `K`/`S` pairs):**
  - `BOUNDED_DL_COMPACT`: `avail` `[0.336,0.358,0.249,0.383,0.263]`, `access` `[0.559,0.588,0.437,0.619,0.456]`, `util` `[0.569,0.598,0.439,0.615,0.455]`. `FULL` `bsk7` `[47,53,46,44,51]` (`att` med `6,037`, yield `0.00809`) vs `EARLY` `[39,75,68,58,55]` (`att` med `6,208`, yield `0.00887`); overlap `[1,2,2,3,1]`. Stage-pair medians `(att, bsk7, yield)`: `ee (2536, 25, 0.00824)`, `el (1356, 13, 0.00886)`, `le (1334, 7, 0.00474)`, `ll (664, 4, 0.00661)`.
  - `LITERAL_DL_COMPACT` twin: `util` min `0.327`, `FULL` `[41,27,34,34,29]` vs `EARLY` `[56,56,27,57,54]`.
  - `BOUNDED_DUAL_TIER` twin: `util` min `0.684`, `FULL` `[42,26,18,39,14]` vs `EARLY` `[41,62,42,41,41]`.
- **E3c exploratory Window-7 active continuation (`1.8M → 2.1M`, medians):**
  - `BOUNDED_DL_COMPACT`: `+12,597` att, `d_union = 316`, `d_u_hard_gen` `[6,8,5,5,11]`, `d_bsk7 = 183`, `d_rel>=6 = 24`, `d_rel>=8 = 4`, W7 `dl_max = 11`.
  - `BOUNDED_DUAL_TIER`: `+8,230` att, `d_union = 1,229`, `d_u_hard_gen` `[6,3,10,4,0]`, `d_bsk7 = 72`, `d_rel>=6 = 15`, `d_rel>=8 = 7`.
  - `UNBOUNDED_LAZY_EXEC`: `+6,253` att, `d_union = 219`, `d_u_hard_gen` `[0,1,5,3,1]`, `d_bsk7 = 71`, `d_rel>=6 = 44`, `d_rel>=8 = 33`.
  - `LITERAL_PRIMSIZE`: `+4,057` att, `d_union = 3`, `d_u_hard_gen` `[3,1,1,2,0]`, `d_bsk7 = 144`, `d_rel>=6 = 59`, `d_rel>=8 = 42`.
  - `PRIM_BFS` extended (`2,098,811` allocs): `u_hard = 13`, `u5_a4 = 37`, `bsk7 = 401`, `rel>=6 = 262`, `rel>=8 = 168`.
- **D2 functional coverage (seed `33107` active entropy / classes of `16`):** `BOUNDED_DL_COMPACT` **`2.930` bits (`16/16`)**, `FIXED_DL11` `2.849` (`16/16`), `BOUNDED_DUAL_TIER` `2.830` (`16/16`), `LITERAL_DL_COMPACT` `2.803` (`16/16`), `EXEC_PRIMSIZE` `2.161` (`16/16`), `UNBOUNDED_LAZY_EXEC` `2.153` (`16/16`), `SCHED_DL` `1.969` (`10/16`).
- **D4 read-only `CLASSIC_20` inventory (seed `33107`, `EVALUATOR_ONLY`):** `BOUNDED_DL_COMPACT`, `LITERAL_DL_COMPACT`, and `FIXED_DL12` reach `17/20` (`gen=adm=ret=17`; `BOUNDED_DUAL_TIER` `17/17/16`) vs `12/20` for `EXEC`/`LAZY`/`LITERAL`/`FIXED_DL11`/`FIFO`/`RANDOM`/`PRIM_BFS` and `7/20` for `SCHED_DL`. The three classics missed across **all** arms (`gen_in = []`) are `V / pair` (`dl=8`), `c4` (`dl=11`), and `F / finch` (`dl=8`).
