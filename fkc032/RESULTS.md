# FKC-032: Functional Organization and Cumulative Intellectual Development — Results

- **Date:** `2026-12-08 KST`
- **Branch:** `research/protomind-fkc-032-functional-organization` (descended from preserved FKC-031 commit `c60d163ba121fb2838e3ffb04beeffc998611869`)
- **Prospective registration commit (before code):** `5f44df186ed0b4a10c61b56ea870c8549a7ead5b`
- **Frozen implementation commit (before confirmatory run):** `21dab6be1b63a05f82c9ca4f9ff21b1131bf7dc9` (`code_or_registry_dirty: false`)
- **Archive:** `results/run.zip` (`68,184` bytes, SHA-256 `bd2503dad6c80237e951edc3d8f76588c54efff20f4df57ce6d0e38c09a1a9fe`) and `results/summary.json` (`11,774` bytes, SHA-256 `e84d42bd0c16abf875965b0ebb72aa05b07bf48e02d46889eced9efe42d77b31`)
- **Foundation & compute:** Pure `{S, K}` combinatory logic, normal-order demand-driven symbolic reduction (de Bruijn levels), CPU only (`0` GPU, `0` gradient), total confirmatory wall time `432.53 s` (`6m 14s` task wall), `6 × 300,000 = 1,800,000` strict pre-attempt hard-cap allocations (+ `300,000` per isolated frozen probe; `2,100,000` extended `PRIM_BFS`), paired seeds `[32117, 32141, 32159, 32173, 32189]` (pilot seed `32001` excluded).
- **Independent blind review:** **PASS_WITH_DISCLOSURES** (`0` P0, `0` P1, `6` P2 interpretive disclosures, `10` P3 minor notes — see `REVIEW_RECORD.md`).
- **Prior phases:** `FKC-001` through `FKC-031` strictly untouched (all 12 frozen FKC-030 verdicts + 5 P2 disclosures and all 11 frozen FKC-031 verdicts + 2 P2 disclosures + 9 P3 notes preserved verbatim).

---

## 1. Frozen confirmatory verdicts (10 hypotheses: 3 SUPPORTED, 7 NOT_SUPPORTED, 0 UNINFORMATIVE)

All verdicts below are frozen exactly as pre-registered and verified against raw `e1.json`, `e2.json`, and `e3.json`. None may be retrospectively changed. Seed order throughout is `[32117, 32141, 32159, 32173, 32189]`.

| ID | Study | Hypothesis | Verdict | Per-seed primary evidence | Key margin / P2 disclosure |
| --- | --- | --- | --- | --- | --- |
| `H1a` | E1a | `multi_class_structural_necessity` | **SUPPORTED** | Base `U_hard` `[33,33,33,34,34]` (med `33`). `NO_DROP` `[4,4,4,2,4]` (drops `[29,29,29,32,30]`, med `−87.9%`). `NO_DUP`, `NO_REORD`, `NO_RNEST` all `[0,0,0,0,0]` (`−100%`). | `4/4` pass numerically (`>= 3` needed), **but see P2-1:** `NO_DUP`/`NO_REORD`/`NO_RNEST` are one identical deterministic 64-element closure collapse (only `2` distinct interventions pass). |
| `H1b` | E1a | `cross_class_complementarity_non_reord` | **SUPPORTED** | `U_hard_non_reord` (`61` targets): `[22,22,22,22,23]` -> `[0,0,0,0,0]` (med drop `22`, `−100%`). | Threshold `>= 25%` and `>= 4`, **but see P2-1:** driven by the same `S`-partial collapse (`4,096` attempts, `1.43%` budget used), not reordering-specific complementarity. |
| `H1c` | E1b | `subtree_ban_exceeds_node_only_ban` | **NOT_SUPPORTED** | `R3` unrecovered excess `[0,0,0,0,0]` (med `0`); net `U_hard` drop `SUBTREE − NODE_ONLY` = `[−8,−5,−4,−9,−5]` (`0/5` wins). | **See P2-2:** `R3` feeds only `[1,1,1,0,0]` late `U_hard` (threshold `>= 4` unreachable); zero-cost skipping of `12.5k–18.7k` pairs boosted `SUBTREE_BAN` by `+4..+11` `U_hard`. |
| `H1d` | E1b | `coherent_lineage_exceeds_matched_random` | **NOT_SUPPORTED** | `R3` `SUBTREE` drops `[−8,−5,−4,−11,−6]` (med `−6`) vs `HIST_MATCHED_CTRL` `[0,6,1,3,6]` (med `+3`); excess `[−8,−11,−5,−14,−12]` (`0/5`). | **See P2-2:** dramatic reversal (pruning prolific low-yield `R3` helped, whereas histogram-matched random deletion hurt). |
| `H2a` | E2a | `frontier_s10_stage2_transfer` | **SUPPORTED** | Utilization `[0.353,0.336,0.289,0.349,0.316]` (min `0.289 >= 0.15`). `bsk7`: `FULL` `[105,95,109,98,86]` (med `98`) vs `EARLY` `[54,42,60,48,43]` (med `48`); gains `[51,53,49,50,43]` (med `+50`), ratios med `2.000×`. | Robust (`5/5`, gate passed by `+0.139`). **See P2-3:** gain comes overwhelmingly from wrapping late `pl=9` entries with `K` or `S` (`63/105` in seed `32117`); no `U_hard` gain. |
| `H2b` | E2b | `next_frontier_s11_stage2_transfer` | **NOT_SUPPORTED** | Utilization `[0.308,0.328,0.272,0.321,0.292]` (min `0.272 >= 0.15`). `bsk7`: `FULL` `[34,29,26,23,21]` (med `26`) vs `EARLY` `[30,31,25,38,25]` (med `30`); gains `[4,−2,1,−15,−4]` (med `−2`), med ratio `0.936×`. | Gate passed (`5/5`); genuine negative evidence at `s=11` under uniform sampling (`2/5` wins). |
| `H2c` | E2c | `full_bank_stage2_transfer` | **NOT_SUPPORTED** | Utilization `[0.817,0.828,0.777,0.826,0.776]` (min `0.776 >= 0.15`). `bsk7`: `FULL` `[2,2,4,2,4]` (med `2`) vs `EARLY` `[1,5,5,5,0]` (med `5`); gains `[1,−3,−1,−3,4]` (med `−1`), med ratio `0.800×`. | **See P2-4:** floor effect (`0–5` hits from `687–943` attempts); low-power negative, not decisive evidence against cross-stage transfer. |
| `H3a` | E3 | `backbone_beats_fifo_forgetting` | **NOT_SUPPORTED** | `U_hard`: `BACKBONE` `[26,27,27,26,31]` (med `27`) vs `FIFO` `[18,23,18,20,22]` (med `20`), paired gains `[8,4,9,6,9]` (med `+8`, `5/5`). `bsk7`: `[777,869,907,713,989]` vs `[1514,2124,926,1443,837]` (`1/5`, med ratio `0.513×`). | `U_hard` passes; `bsk7` fails sharply. **See P2-5:** `BACKBONE` degenerates into a near-frozen bank. |
| `H3b` | E3 | `backbone_retains_reach_with_low_memory` | **NOT_SUPPORTED** | Peak eff. retention savings `[0.908,0.908,0.912,0.898,0.908]` vs `EXEC_PRIMSIZE` (`36,937` vs `395,344`). `U_hard` med `27 < 28.05` (`0.85 × 33`). `rel_proper_ge6`: `[460,487,508,424,533]` vs `DL_COMPACT` `[662,678,660,668,679]` (`0/5`, med ratio `0.718×`). | Memory passes (`−90.8%` vs eager, `−66.7%` vs lazy); both `U_hard` (`−1.05`) and `rel_proper_ge6` (`0/5`) fail. **See P2-5, P2-6.** |
| `H3c` | E3 | `backbone_beats_random_replacement` | **NOT_SUPPORTED** | `U_hard`: `BACKBONE` `[26,27,27,26,31]` vs `RANDOM` `[29,26,26,29,21]` (gains `[−3,1,1,−3,10]`, `3/5`, med `+1`). `bsk7`: med `869` vs `881` (`1/5`). | Fails on both `U_hard` (`< 5/5`, `< +3`) and `bsk7`. **See P2-5.** |

---

## 2. Unbiased evaluation universe & Theorem T2 (`EVALUATOR_ONLY`)

- **Panels (never exposed to any autonomous learner):** `U_core = 267`, `U_ext = 375`, `RawSK_{<=7} = 1,261` distinct canonical behaviors (`20,134` trees, `82` abstains), `U_hard = U_ext \ RawSK_{<=7} = 350`, `U5_a3 = 2,459`, `U5_a4 = 5,639`.
- **Intrinsic Curry–Feys structural-class complements of `U_hard`:** `non_drop = 350`, `non_dup = 116`, `non_reord = 61`, `non_rnest = 67`.
- **Theorem `T2` (`0` basis violations, `0` pigeonhole violations):**
  - Basis classification (`(drops, dups, reorders, right_nested)`): `I = 0000`, `K = 1000`, `B = 0001`, `C = 0010`, `W = 0100`, `S = 0111`.
  - Pigeonhole check: `0 / 5,639` members of `U5_a4` satisfy `dups_var == False` (since `leaves = 5 > arity <= 4` and all variables occur at least once).
  - 16-signature entropy tables:

| Panel | Total | Active classes (`/16`) | Entropy (bits) | Largest classes (`code: count`) |
| --- | ---: | ---: | ---: | --- |
| `RawSK_{<=7}` | `1,261` | `13` | `2.4234` | `0101: 440`, `0111: 313`, `1101: 210`, `1111: 165` |
| `U_ext` | `375` | `8` | `2.2828` | `0111: 148`, `0011: 92`, `0101: 56`, `0110: 37` |
| `U_hard` | `350` | `7` | `2.2036` | `0111: 139`, `0011: 92`, `0101: 50`, `0110: 36` |
| `U5_a4` | `5,639` | `4` | `0.8617` | `0111: 4662`, `0101: 607`, `0110: 333`, `0100: 37` |

- **Proof DAG replay (seed `32117`):** `EXEC_PRIMSIZE` `106` nodes (`verify_allocs = 1,508`), `LITERAL_PRIMSIZE` `102` nodes (`verify_allocs = 1,469`), both verified end-to-end.

---

## 3. E1a: Structural-class admission ablations (`EVALUATOR_ONLY` interventions, medians across 5 seeds)

| Arm | `U_hard` | `non_reord` | `non_dup` | `non_rnest` | `U5_a4` | `bsk7` | `rel>=6` | `rel>=8` | Distinct | Bank | Attempts | Exec allocs | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `PRIM_BFS` (`1.8M`, 1 run) | `12` | — | — | — | `36` | `397` | `261` | — | `4,136` | — | `102,982` | `1,798,837` | — |
| `PRIM_BFS` (`2.1M`, 1 run) | `13` | — | — | — | `37` | `401` | `262` | `168` | `4,372` | — | `117,598` | `2,098,811` | `3.28` |
| `LITERAL_PRIMSIZE` | `29` | `20` | `3` | `9` | `60` | `1,109` | `553` | `392` | `11,871` | `11,871` | `28,629` | `1,798,843` | `3.71` |
| `EXEC_PRIMSIZE` | `33` | `22` | `3` | `9` | `67` | `1,329` | `666` | `476` | `16,504` | `16,504` | `41,994` | `1,798,867` | `6.28` |
| `EXEC_NO_DROP` | `4` | `4` | `0` | `1` | `13` | `124` | `136` | `96` | `5,191` | `4,304` | `8,114` | `1,799,025` | `4.17` |
| `EXEC_NO_DUP` | `0` | `0` | `0` | `0` | `1` | `60` | `0` | `0` | `106` | `64` | `4,096` | `25,799` | `0.07` |
| `EXEC_NO_REORD` | `0` | `0` | `0` | `0` | `1` | `60` | `0` | `0` | `106` | `64` | `4,096` | `25,799` | `0.07` |
| `EXEC_NO_RNEST` | `0` | `0` | `0` | `0` | `1` | `60` | `0` | `0` | `106` | `64` | `4,096` | `25,799` | `0.07` |

- `filtered_u_hard` was `[0,0,0,0,0]` in all four ablation arms.
- **Mechanism behind the 64-element closure (P2-1):** Primitive `S` has signature `0111` (`dups=T, reorders=T, right_nested=T`). Rejecting any one of `dups`, `reorders`, or `right_nested` rejects the exact same `42` derived partial applications of `S`, leaving the exact same `62` derived entries (`I` `0000` + `61` pure-drop combinators `1000`, `H = 0.119` bits) plus `{K, S}` (`64` total). After all `64 × 64 = 4,096` ordered pairs are evaluated (`25,799` allocs = `1.43%` of budget), the scheduler exhausts (`min_incomplete_sum = None`).
- **Genuine structural necessity verified:** In pure `{S, K}`, `EXEC_NO_DROP` cleanly replicates FKC-031 `H1a` (`33 -> 4`, med `−87.9%`, `1,799,025` allocs spent across `3,619` active entries in `5` signature classes, `H = 0.802` bits), and any prohibition that blocks `S`-partials collapses binary synthesis immediately to a finite `64`-element algebra (`0` `U_hard`, `0` `rel>=6`). Separating `dups`, `reorders`, and `right_nested` individually requires a richer basis or partial-application allowance (an open design finding, not a bug).

---

## 4. E1b: Strictly Window-1-observable lineage knockouts (`EVALUATOR_ONLY`)

| Root (`prim_leaves`) | Selected root (all 5 seeds) | Subtree sizes | Regime | `U_hard` drop (per seed) | Med drop | `U5_a4` drop | `attr` late `U_hard` | Unrec `attr` | Direct W2–W6 rec/dep | Skipped pairs |
| --- | --- | --- | --- | --- | ---: | --- | --- | --- | --- | --- |
| `R3` (`pl=3`) | `[3,[[[0,1],2],[[1,[0,1]],2]]]` (`0101`, `dl=16`) | `[1102,1282,1169,1258,1241]` | `NODE_ONLY_BAN` | `[0,0,0,−2,−1]` | `0` | `[−1,−1,0,0,−1]` | `[1,1,1,0,0]` | `[0,0,0,0,0]` | `0/0` (all) | `516–948` |
| `R3` (`pl=3`) | same | same | `SUBTREE_BAN` | `[−8,−5,−4,−11,−6]` | **`−6`** | `[−9,−11,−8,−8,−9]` | `[1,1,1,0,0]` | `[0,0,0,0,0]` | `1/1,1/1,1/1,0/0,0/0` | `12,492–18,697` |
| `R3` (`pl=3`) | same | same | `HIST_MATCHED_CTRL` | `[0,6,1,3,6]` | **`+3`** | `[2,2,4,5,9]` | `[1,1,1,0,0]` | `[0,0,0,0,0]` | `1/6,2/10,3/5,2/7,2/9` | `8,825–15,033` |
| `R4` (`pl=4`) | `0111`, `dl=22` | `[302,325,320,301,317]` | `NODE_ONLY_BAN` | `[0,0,0,−2,−1]` | `0` | `[−1,−1,0,0,−1]` | `[1,0,0,0,0]` | `[0,0,0,0,0]` | `0/0` (all) | `156–196` |
| `R4` (`pl=4`) | same | same | `SUBTREE_BAN` | `[−1,0,0,−3,−1]` | `−1` | `[−4,−3,0,0,−1]` | `[1,0,0,0,0]` | `[0,0,0,0,0]` | `1/1,0/0,0/0,0/0,0/0` | `2,132–3,216` |
| `R4` (`pl=4`) | same | same | `HIST_MATCHED_CTRL` | `[1,1,3,−3,0]` | `+1` | `[−1,0,2,2,0]` | `[1,0,0,0,0]` | `[0,0,0,0,0]` | `0/1,1/2,2/5,0/0,0/1` | `2,135–3,126` |

- **Scientific finding (consistent with FKC-031 `H3b`):** Maximizing Window-1 subtree size selects a **prolific low-yield bloat lineage** (`R3`, `~28%` of W1 bank, yet feeding only `0–1` late `U_hard` targets). Deleting `R3`'s entire subtree freed `12.5k–18.7k` pairs (`attempts` rose to `41.6k–58.2k`) and **increased `U_hard` by `+4..+11` (med `+6`) and `U5_a4` by `+8..+11`** in `5/5` seeds, whereas removing the exact same `prim_leaves` histogram uniformly at random (`HIST_MATCHED_CTRL`) hit genuinely productive lineages (`direct_dep` = `5–10` per seed, recovery only `10/37 = 27.0%`) and **reduced `U_hard` by med `−3` (`drop = +3`)**.
- **Scope limit (P2-2):** As observed by the blind reviewer, a *different* `pl=3` W1 root (`eid=13` in seed `32117`) feeds `14/20` late `U_hard` entries, and `HIST_MATCHED_CTRL` overlapped `SUBTREE_BAN` by `281/1,102` entries in seed `32117`. Thus E1b falsifies "largest W1 subtree = core backbone" without testing high-`U_hard`-yield lineages.

---

## 5. E2: Unbiased uniform frozen Stage-2 transfer probes (`<= 300,000` allocs)

| Probe | Avail. (med) | Access. (med) | Util. (min / med) | Gate (`>=0.15` 5/5) | `bsk7` `FULL` (med) | `bsk7` `EARLY` (med) | Med gain | Med ratio | `U_hard` `F` vs `E` | `rel>=6` `F` vs `E` |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `E2a_EXEC_S10` (`H2a`) | `0.6015` | `0.3251` | `0.2891 / 0.3361` | PASS | `[105,95,109,98,86]` (`98`) | `[54,42,60,48,43]` (`48`) | **`+50`** | **`2.000×`** | `[1,3,2,2,1]` vs `[2,1,1,0,0]` | `[59,40,47,52,39]` vs `[25,23,34,22,27]` |
| `E2a_LITERAL_S10` (twin) | `0.5303` | `0.2736` | `0.0885 / 0.2803` | **FAIL** (seed `32159`) | `[70,44,38,75,57]` (`57`) | `[41,46,48,36,30]` (`41`) | `+27` | `1.707×` | `[1,0,1,0,2]` vs `[3,1,0,1,1]` | `[33,21,19,37,29]` vs `[21,22,22,17,14]` |
| `E2b_EXEC_S11` (`H2b`) | `0.6015` | `0.3140` | `0.2716 / 0.3075` | PASS | `[34,29,26,23,21]` (`26`) | `[30,31,25,38,25]` (`30`) | `−2` | `0.936×` | `[0,0,0,0,0]` vs `[0,1,0,1,0]` | `[21,16,19,14,12]` vs `[18,17,16,21,10]` |
| `E2c_EXEC_BANK` (`H2c`) | `0.6015` | `0.8412` | `0.7760 / 0.8166` | PASS | `[2,2,4,2,4]` (`2`) | `[1,5,5,5,0]` (`5`) | `−1` | `0.800×` | `0` vs `0` | `[1,0,4,1,1]` vs `[1,3,4,4,0]` |

- **Pooled 5-seed stage-pair breakdown (`FULL` arm, `new_bsk7 / attempts` and `new_u_hard`):**
  - `E2a_EXEC_S10`: `ee` = `186 / 15,095` (`1.23%`, `2` `U_hard`), **`el` = `272 / 3,741` (`7.27%`, `0` `U_hard`, only `160,818` allocs)**, `le` = `35 / 3,672` (`0.95%`, `7` `U_hard`), `ll` = `0 / 0`. **P2-3:** `55.2%` of all `FULL` `bsk7` hits come from cheap `early x late` (`K` or `S` applied to a late `pl=9` entry — `63/105` in seed `32117` replay: `K` `26`, `S` `37`).
  - `E2b_EXEC_S11`: `ee` = `108 / 12,609` (`0.86%`), `el` = `10 / 2,713` (`0.37%`), `le` = `15 / 2,805` (`0.53%`), `ll` = `0 / 0` (`0` `U_hard` across all strata).
  - `E2c_EXEC_BANK`: `ee` = `2 / 866`, `el` = `4 / 1,023`, `le` = `7 / 1,102`, `ll` = `1 / 1,448` (`0` `U_hard`; **P2-4** floor effect).
- **Exploratory `E2d_PL9_MATCHED_DIAG` (cardinality-matched `K, S x pl=9` cohort, `n = 1,916..4,138`):** Late (W4–W6) `pl=9` entries outperformed early (W2–W3) `pl=9` entries in `5/5` seeds on `bsk7` (`[179,220,251,203,205]` vs `[54,46,69,72,54]`, `~3.5×`, overlap `0, 0, 2, 0, 0`), `rel>=6` (`[73,99,106,94,89]` vs `[30,16,26,29,21]`), and `U_hard` (`[1,1,0,0,3]` vs `[0,0,0,0,0]`), while also executing `~1.7×` more attempts per `300k` allocs (`4,484–5,196` vs `2,588–3,280`).
- **Literal control twin (`E2a_LITERAL_S10`, not a confirmatory hypothesis):** Falls below the `0.15` utilization gate on seed `32159` (`0.0885`) -> classified **`UNINFORMATIVE`** (3 of the 4 seeds that cleared the gate showed `+27..+39` gains, while seed `32141` at `0.180` util gave `−2`).

---

## 6. E3: Bounded working-bank retention & organization (`K_cap = 2,000`, `LAZY_EXEC R = 2`, medians across 5 seeds)

| Arm | `U_hard` (med) | `U5_a4` | `bsk7` (med) | `rel>=6` (med) | `rel>=8` | Peak eff. ret. | Tombstone (final) | Evict / Rej | Recon | Attempts | Wall (s) | `H_act` (`cls`) | `D4` (`/20`) |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: |
| `LITERAL_PRIMSIZE` | `[29,31,30,29,28]` (`29`) | `60` | `1,109` | `553` | `392` | `23,738` | `0` | `0 / 0` | `0` | `28,629` | `3.71` | `2.175` (`16`) | `12` |
| `EXEC_PRIMSIZE` | `[33,33,33,34,34]` (`33`) | `67` | `1,329` | `666` | `476` | `395,344` | `0` | `0 / 0` | `0` | `41,994` | `6.28` | `2.137` (`16`) | `12` |
| `UNBOUNDED_LAZY_EXEC` | `[33,33,33,32,33]` (`33`) | `65` | `1,289` | `642` | `460` | `110,776` | `0` | `0 / 0` | `0` | `39,292` | `5.69` | `2.149` (`16`) | `12` |
| `BOUNDED_STATIC_SMALL` | `[26,27,27,26,35]` (`27`) | `57` | `869` | `487` | `324` | `36,950` | `0` | `0 / 12,830` | `0` | `39,275` | `5.53` | `2.240` (`14`) | `13` |
| `BOUNDED_BACKBONE` | `[26,27,27,26,31]` (`27`) | `57` | `869` | `487` | `324` | `36,937` | `0` | `12,556 / 0` | `1,380` | `40,304` | `6.14` | `2.240` (`14`) | `12` |
| `BOUNDED_FIFO_RECENT` | `[18,23,18,20,22]` (`20`) | `46` | `1,443` | `673` | `529` | `25,275` | `9,314` | `15,841 / 0` | `9,809` | `33,327` | `5.82` | `1.928` (`15`) | `13` |
| **`BOUNDED_DL_COMPACT`** *(exploratory highlight)* | **`[55,49,52,49,52]` (`52`)** | **`132`** | **`1,830`** | **`668`** | `312` | **`21,073`** | `14` | `6,576 / 14,651` | `230` | **`78,873`** | `5.21` | **`2.906` (`16`)** | **`17`** |
| `BOUNDED_RANDOM_EVICT` | `[29,26,26,29,21]` (`26`) | `46` | `881` | `494` | `359` | `44,683` | `1,682` | `11,006 / 0` | `3,126` | `26,388` | `6.02` | `2.117` (`13`) | `12` |

---

## 7. Exploratory findings (NOT confirmatory verdicts — must remain separated)

1. **Adaptive capacity-bounded compactness (`BOUNDED_DL_COMPACT`) outperformed every unbounded and bounded arm across almost every metric (except `rel_proper_ge8`):**
   - Maintained purely the `2,000` smallest-`dl` active derived entries (`0` evaluator panels, `0` human functional categories, `0` hard-coded `dl` threshold).
   - Achieved `U_hard = 52` (`+57.6%` over unbounded `EXEC_PRIMSIZE` `33`), `U5_a4 = 132` (`1.97×` vs `67`), `proper_beyond_sk7 = 1,830` (`+37.7%` vs `1,329`), and **matched unbounded `EXEC_PRIMSIZE` on `rel_proper_ge6` (`668` vs `666`)** — contrasting starkly with FKC-031's rigid `FILTER_DL_CAP10` cap, which collapsed `rel_proper_ge6` by `−90.6%`. Only `rel_proper_ge8` dipped (`312` vs `476`, `−34.5%`).
   - Used the **lowest peak effective memory** of any arm (`21,073` nodes = `−94.7%` vs eager `EXEC_PRIMSIZE`, `−81.0%` vs `UNBOUNDED_LAZY_EXEC`, `tombstone = 14`), ran faster in wall time (`5.21 s` vs `6.28 s`), and executed **`78,873` attempts** (`1.88×` vs `41,994`) because compact rules canonize cheaply (`canon_allocs = 435k` vs `818k`).
   - Emergent functional coverage (`D2`, strictly post-hoc, seed `32117`): highest active entropy **`H_act = 2.906` bits across all `16/16` structural classes** (vs `2.137` for `EXEC_PRIMSIZE`).
   - Read-only classic combinators (`D4`, seed `32117`): **`17 / 20`** (uniquely discovering **`C` (flip)** and **`c3` (Church 3)**, plus **`B1` (blackbird)**, **`L` (lark)**, and **`U` (Turing)** — vs `12/20` for `EXEC_PRIMSIZE`, `LITERAL_PRIMSIZE`, `UNBOUNDED_LAZY_EXEC`, `BACKBONE`, `RANDOM`, and `PRIM_BFS`; only `V`, `c4`, `F` remained unfound).
   - **Important caveat (P2-6):** `E3` credits discoveries upon generation before admission rejection (`353/662` of `DL_COMPACT`'s seed-`32117` `rel_proper_ge6` outputs were generated without being retained in the active `2,000`-entry bank). This reveals a separation between *working-library compactness* and *output-space reach*, and warrants prospective confirmatory testing in a future phase (including wall-clock matched, admitted-only, and varying-`K_cap` controls).
2. **`BOUNDED_BACKBONE` tie-break degeneracy (P2-5):** Minimizing `(live_children, -prim_leaves, -eid)` always evicts the newest `live_children=0` entry on the very next admission, degenerating into `BOUNDED_STATIC_SMALL` (`first 1,999 entries + 1 churn slot`). A genuine cohesion policy needs a grace period or child-bearing tenure before eviction eligibility.
3. **Lineage-level bloat trap (`E1b`):** Pruning the single largest Window-1 `pl=3` subtree (`R3`, `~1,200` entries, `0101`, `dl=16`) yielded **`+6` median `U_hard`** (`+4..+11`, `5/5` seeds) while random histogram-matched deletion lost **`−3` median `U_hard`**. Early descendant count is negatively aligned with compact hard discovery.
4. **Late-stage `pl=9` quality asymmetry (`E2d`):** Matched 1-to-1 on cardinality at exact `prim_leaves = 9`, W4–W6 entries produced `~3.5×` more new `proper_beyond_sk7` hits than W2–W3 entries with `0–2` overlap, driven partly by `~1.7×` lower evaluation cost per attempt and partly by `~2×` higher yield per attempt.

---

## 8. D1 step & allocation ledger (medians across 5 seeds; `PRIM_BFS` 1 run)

| Arm | `prim_steps` | `macro_steps` | `eval_allocs` | `canon_allocs` | `compile_allocs` | `exec_allocs` | `sched_ops` | `cpu_sec` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `PRIM_BFS` (`1.8M`) | — | `0` | — | — | `0` | `1,798,837` | `102,983` | — |
| `PRIM_BFS` (`2.1M`) | `710,724` | `0` | `1,732,648` | `366,163` | `0` | `2,098,811` | `117,599` | `3.27` |
| `LITERAL_PRIMSIZE` | `439,948` | `0` | `1,235,209` | `563,636` | `0` | `1,798,843` | `28,681` | `3.72` |
| `EXEC_PRIMSIZE` | `116,213` | `149,947` | `981,237` | `817,572` | `0` | `1,798,867` | `42,058` | `6.27` |
| `EXEC_NO_DROP` | `107,054` | `102,246` | `1,148,745` | `650,280` | `0` | `1,799,025` | `8,183` | `4.16` |
| `EXEC_NO_DUP/REORD/RNEST` | `187` | `4,453` | `25,799` | `0` | `0` | `25,799` | `4,409` | `0.08` |
| `UNBOUNDED_LAZY_EXEC` | `124,097` | `148,563` | `920,830` | `735,744` | `141,440` | `1,798,889` | `39,349` | `5.69` |
| `BOUNDED_STATIC_SMALL` | `95,026` | `165,911` | `992,994` | `749,722` | `62,101` | `1,799,042` | `39,340` | `5.52` |
| `BOUNDED_BACKBONE` | `91,522` | `168,346` | `909,602` | `823,089` | `62,069` | `1,799,188` | `40,370` | `6.14` |
| `BOUNDED_FIFO_RECENT` | `411,165` | `28,297` | `1,002,359` | `484,476` | `300,891` | `1,798,835` | `33,518` | `5.80` |
| `BOUNDED_DL_COMPACT` | `95,274` | `296,382` | `1,299,984` | `435,445` | `63,386` | `1,798,835` | `78,982` | `5.16` |
| `BOUNDED_RANDOM_EVICT` | `252,607` | `64,389` | `905,464` | `616,093` | `286,590` | `1,798,891` | `26,512` | `6.00` |

Note: `eval_allocs + canon_allocs + compile_allocs == exec_allocs` holds identically on every individual window across every arm (medians of separate columns need not sum identically).
