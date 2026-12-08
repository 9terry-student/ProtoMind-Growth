# FKC-031: Developmental Value of Acquired Knowledge — Results

- **Date:** `2026-12-08 KST`
- **Branch:** `research/protomind-fkc-031-developmental-value` (descended from preserved FKC-030 commit `6a5749618cb8ecfd3dc8dca50659f804f84a9aa3`)
- **Prospective registration commit (before code):** `d9f2fdc155300846da597dfab3d9bbd43eb8db27`
- **Frozen implementation commit (before confirmatory run):** `b971213f41505532e39fbf607283b77ee262d4ff` (`code_or_registry_dirty: false`)
- **Archive:** `results/run.zip` (`76,249` bytes, SHA-256 `e50e96a3dc5b8cab52e6a15ee74ab08d6a7a1a13a67db7a0e4f64bf848294bd7`) and `results/summary.json` (`9,015` bytes, SHA-256 `51a4d6153ddcca7cc61627b1f3c3f3730dd8b969f8b3f6b967b4e435ad021c30`)
- **Foundation & compute:** Pure `{S, K}` combinatory logic, normal-order demand-driven reduction, CPU only (`0` GPU, `0` gradient), total confirmatory wall time `579.83 s` (`9m 40s`), `6 × 300,000 = 1,800,000` strict pre-attempt hard-cap allocations (+ `300,000` frozen transfer, `2.0 s` interleaved wall-clock), paired seeds `[31121, 31139, 31151, 31177, 31193]`.
- **Independent blind review:** **PASS_WITH_DISCLOSURES** (`0` P0/P1, `2` P2 interpretive disclosures, `9` P3 notes — see [REVIEW_RECORD.md](REVIEW_RECORD.md)).
- **Prior phases:** `FKC-001` through `FKC-030` strictly untouched (all 12 frozen FKC-030 verdicts preserved).

---

## 1. Frozen confirmatory verdicts (11 hypotheses: 5 SUPPORTED, 6 NOT_SUPPORTED)

| ID | Study | Hypothesis | Verdict | Primary evidence (5 paired seeds unless noted) | Key caveat / margin |
| --- | --- | --- | --- | --- | --- |
| `H1a` | E1 | `irrelevant_knowledge_necessity` | **SUPPORTED** | `LITERAL`: `29 -> 4` (drops `[27,24,25,26,27]`, med `−86.2%`); `EXEC`: `33 -> 4` (drops `[31,29,29,29,33]`, med `−87.9%`) | Robust (`5/5` on both modes; threshold `>= 25%` and `>= 8`) |
| `H1b` | E1 | `high_dl_stepping_stone_necessity` | **NOT_SUPPORTED** | `LITERAL`: `29 -> 23` (drops `[6,5,6,7,6]`, med `−20.7%`); `EXEC`: `33 -> 37` (drops `[-3,-4,-3,-4,-2]`, gain `+4`) | Same verdict under `admitted_u_hard` / `u_hard_dl_le10` |
| `H1c` | E1 | `hub_knockout_exceeds_matched_control` | **NOT_SUPPORTED** | `TOP10_HUBS` drops `[-6,5,8,7,-4]` vs `MATCHED10_CTRL` `[0,0,0,0,-5]`; excess `[-6,5,8,7,1]` (`4/5 > 0`) | Robust (fails `5/5` requirement; hub KO gained `+6` on seed `31121`) |
| `H1d` | E1 | `alternative_path_route_around` | **SUPPORTED** | Seed `31121` individual `hard_ban`: `79 / 86 = 0.9186` pooled recovery (threshold `>= 0.25`) | **P2-2 disclosure:** `73/86` did not use the hub as a direct W2–W6 parent; direct-dependent recovery is **`6 / 13 = 0.4615`** |
| `H2a` | E2 | `exec_only_charged_beats_literal_charged` | **SUPPORTED** | `EXEC_CHARGED` `[32,30,31,31,32]` (med `31`) vs `LITERAL_CHARGED` `[29,28,29,30,29]` (med `29`); paired gains `[+3,+2,+2,+1,+3]`, med **`+2`** | Exact boundary (`med == 2`, threshold `>= +2`; reverses FKC-030 loss) |
| `H2b` | E2 | `lazy_exec_storage_savings_and_reach` | **SUPPORTED** | Retention savings `70.62%–71.35%` (`382,939 -> 110,808` med, `5/5 >= 30%`); `LAZY_EXEC` med `U_hard = 33` (`>= 33 - 2`) | Robust (`0` median `U_hard` loss; `4,368` compiled, `0` failures) |
| `H2c` | E2b | `exec_only_wall_beats_literal` | **NOT_SUPPORTED** | `2.0 s` wall-clock `U_hard`: `EXEC` `[17,23,21,19,16]` (med `19`) vs `LITERAL` `[22,23,21,18,23]` (med `22`); `1/5` wins | Robust (`PRIM_BFS` med `2`) |
| `H2d` | E2b | `lazy_exec_wall_beats_literal` | **NOT_SUPPORTED** | `2.0 s` wall-clock `U_hard`: `LAZY_EXEC` `[20,17,21,15,23]` (med `20`) vs `LITERAL` med `22`; `0/5` wins | Robust (`PRIM_BFS` med `2`) |
| `H3a` | E3 | `early_generative_yield_predicts_future_rate` | **SUPPORTED** | `EXEC_UNIFORM` `both_active_cohort` (`n = 94`): `rho(early_novelty_yield, late_novelty_rate) = +0.913268` vs `rho(dl) = +0.291347` | Robust numerically; narrow cohort (`94/4,270`, all W1 eids `2–95`) |
| `H3b` | E3 | `novelty_value_feedback_beats_controls` | **NOT_SUPPORTED** | `EXEC_NOVELTY_VALUE` `[14,14,13,13,14]` (med `14`) vs `SHUFFLED` `[26,31,21,24,24]` (med `24`) and `EXEC_PRIMSIZE` (med `33`) | Robust dramatic reversal (`−10` vs shuffled, `−19` vs fixed `primsize`) |
| `H3c` | E3 | `stage2_knowledge_causal_transfer` | **NOT_SUPPORTED** | `FROZEN_W6_FULL` == `FROZEN_W6_EARLY_ONLY` on `5/5` seeds (`[54,100,42,128,101]`, ratio `1.0`, `late_parent_frac = 0.0`) | **P2-1 disclosure:** unpowered / frontier-masked test; NOT evidence against Stage-2 transfer |

---

## 2. Unbiased evaluation universe & Theorem T1 (`EVALUATOR_ONLY`)

- **Panels (never exposed to learners):** `U_core = 267`, `U_ext = 375`, `RawSK_{<=7} = 1,261` distinct canonical behaviors (`20,134` trees, `82` abstains), `U_hard = U_ext \ RawSK_{<=7} = 350` (`243` with `dl <= 10`, `107` arity-4 with `dl = 11`), `U5_a3 = 2,459`, `U5_a4 = 5,639`.
- **Independent reviewer check on the 82 `RawSK_{<=7}` abstains:** under loosened limits, `73/82` normalized and `0` landed in `U_hard` (`9` non-normalizing).
- **Theorem T1 (elementary $\lambda I$ excess-leaf invariant, $\mathrm{excess}(M) = \mathrm{var\_occ}(M) - \mathrm{lambdas}(M) \ge n$):**
  - Exhaustive check over pure `{S}` trees of leaf counts $n = 1..8$: **`626`** trees total, **`541`** normalized, **`0`** violations. (Leaf counts `1–6` had `0` abstains.)
  - Panel hits from pure `{S}`: `U_ext = 1` (`S` alone), `U_hard = 0`, `U5_a4 = 1` (`S S` alone). Every remaining element requires the variable-dropping primitive `K`.
  - *Classification note:* The finite check ($n \le 8$) is an exhaustive computation; the general all-$n$ statement rests on elementary $\lambda I$ monotonicity (not a machine-checked proof in Lean/Coq).

---

## 3. Study E1 — Causal Developmental Value

### 3.1 Baselines & class-level admission interventions (`<= 1,800,000` allocs, strict hard cap)

| Arm | `U_hard` (5 seeds, med) | `U_hard` (`dl<=10`) | `filt_uh` | `U5_a4` med | `beyond_SK7` med | `rel_ge6` med | `rel_ge8` med | `distinct` med | `attempts` med | `dup` rate | `abs` rate | `retention` med | `budget_max` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `PRIM_BFS` (`1.8M`, 1 run) | `12` | — | — | `36` | `397` | `261` | — | `4,136` | `102,980` | — | `0.0058` | `0` | `1,798,829` |
| `PRIM_BFS` (`2.1M` ext) | `13` | — | — | `37` | `401` | `262` | — | `4,372` | `117,596` | — | — | `0` | `2,098,803` |
| `LITERAL_PRIMSIZE` | `[29,28,29,30,29]` (**29**) | `29` | `0` | `59` | `1,202` | `596` | `426` | `13,622` | `31,989` | `0.5554` | `0.0190` | `27,240` | `1,799,273` |
| `EXEC_PRIMSIZE` | `[33,33,33,33,35]` (**33**) | `33` | `0` | `66` | `1,305` | `652` | `469` | `15,883` | `40,956` | `0.5864` | `0.0232` | `382,939` | `1,799,374` |
| `LITERAL_RELEVANT_ONLY` | `[2,4,4,4,2]` (**4**) | `4` | `0` | `13` | `120` | `132` | `95` | `3,343` | `6,481` | `0.1629` | `0.1669` | `6,682` | `1,799,567` |
| `EXEC_RELEVANT_ONLY` | `[2,4,4,4,2]` (**4**) | `4` | `0` | `14` | `124` | `135` | `96` | `3,994` | `8,388` | `0.1762` | `0.1541` | `146,104` | `1,799,796` |
| `LITERAL_DL_CAP10` | `[23,23,23,23,23]` (**23**) | `21` | `2` | `33` | `451` | `46` | `8` | `1,314` | `65,518` | `0.8023` | `0.0305` | `2,624` | `1,799,401` |
| `EXEC_DL_CAP10` | `[36,37,36,37,37]` (**37**) | `35` | `2` | `55` | `713` | `61` | `8` | `1,625` | `143,141` | `0.8047` | `0.0347` | `13,887` | `1,799,234` |

- **Proof DAG replay (`seed 31121`):**
  - `EXEC_PRIMSIZE`: `106` nodes (**`21`** irrelevant non-primitive nodes), `verify_steps = 240`, `verify_allocs = 1,019`.
  - `LITERAL_PRIMSIZE`: `96` nodes (**`18`** irrelevant non-primitive nodes), `verify_steps = 220`, `verify_allocs = 950`.
- **Key findings (E1 filters):**
  - **Derived variable-dropping knowledge is causally necessary (`H1a`):** Keeping primitive `K` available is insufficient; excluding derived irrelevant combinators (`filtered_distinct` med `869` / `887`) collapses `U_hard` by **`86.2%–87.9%`**, increases abstain rate `~8×` (`0.019 -> 0.167`, `0.023 -> 0.154`), and collapses `U5_a4` (`59 -> 13`, `66 -> 14`). Zero `U_hard` targets were filtered (`filtered_u_hard = 0` on all 10 runs).
  - **Compactness vs structural reach trade-off (`H1b`):** Capping admitted bank entries at `dl <= 10` shrinks the bank by `~90%` (`15,883 -> 1,625` on `EXEC`), doubling the syntactic frontier (`max_prim_leaves` `10 -> 20` on `EXEC`, `9 -> 18` on `LITERAL`) and increasing attempts `3.5×` (`40,956 -> 143,141` on `EXEC`). Because compiled compact rules execute cheaply (`406,112` `macro_steps` vs `64,479` `prim_steps`), **`EXEC_DL_CAP10` discovers more compact `U_hard` (`37` vs `33`, even `35` vs `33` on `dl <= 10` alone)**. Simultaneously, larger/deeper discovery collapses: `U5_a4` `66 -> 55`, `beyond_SK7` `1,305 -> 713` (`−45%`), `rel_proper_ge6` `652 -> 61` (`−90.6%`), and `rel_proper_ge8` `469 -> 8` (`−98.3%`).

### 3.2 Offline counterfactual knockouts (`EVALUATOR_ONLY`, from exact Window-1 snapshot)

**Group 5-seed simultaneous `hard_ban` (`TOP10_HUBS` vs `MATCHED10_CTRL`, Windows 2–6):**

| Seed | Baseline `U_hard` | Hub KO `U_hard` (drop) | Hub `attr_union` / `recovered` | Ctrl KO `U_hard` (drop) | Excess drop (`hub - ctrl`) |
| ---: | ---: | --- | --- | --- | ---: |
| `31121` | `33` | `39` (`−6`) | `20` / `13` (`65%`) | `33` (`0`) | `−6` |
| `31139` | `33` | `28` (`+5`) | `20` / `12` (`60%`) | `33` (`0`) | `+5` |
| `31151` | `33` | `25` (`+8`) | `20` / `11` (`55%`) | `33` (`0`) | `+8` |
| `31177` | `33` | `26` (`+7`) | `20` / `12` (`60%`) | `33` (`0`) | `+7` |
| `31193` | `35` | `39` (`−4`) | `22` / `15` (`68%`) | `40` (`−5`) | `+1` |

Because banning pairs frees allocation budget (skipped pairs cost `0` allocs), simultaneous knockouts can redirect search into more productive frontier regions (`+6` and `+4` on hub KO; `+5` on ctrl KO in seed `31193`).

**Individual seed `31121` knockouts (10 single-entry runs per regime):**
- Individual `MATCHED10_CTRL` `hard_ban` drops: `[0, 0, 0, 0, 0, 0, 0, 0, 0, 0]`.
- Individual `TOP10_HUBS` `hard_ban` & `soft_drop`:

| Hub `eid` | `pl` | `dl` | `rel` | `arity` | Attributed late `U_hard` | `hard_ban` drop / rec | `soft_drop` drop / rec | Reconstructed (`window`, `new_eid`, `allocs`) |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| `5` | `2` | `12` | `1` | `3` | `14` | `−2` / `13` (`0.929`) | `−2` / `13` | Yes (`W2`, `4358`, `298,929`) |
| `3` | `2` | `3` | `0` | `2` | `13` | `+1` / `12` (`0.923`) | `+1` / `12` | Yes (`W2`, `4372`, `305,860`) |
| `4` | `2` | `11` | `0` | `4` | `13` | `0` / `13` (`1.000`) | `0` / `13` | Yes (`W2`, `4372`, `305,867`) |
| `13` | `3` | `13` | `1` | `4` | `13` | `+1` / `12` (`0.923`) | `+1` / `12` | Yes (`W2`, `4730`, `363,324`) |
| `7` | `3` | `7` | `1` | `2` | `8` | `+1` / `7` (`0.875`) | `+1` / `7` | Yes (`W2`, `4369`, `303,372`) |
| `17` | `4` | `7` | `1` | `2` | `6` | `+1` / `5` (`0.833`) | `+1` / `5` | Yes (`W2`, `4367`, `301,564`) |
| `21` | `4` | `8` | `1` | `3` | `6` | `+1` / `5` (`0.833`) | `+1` / `5` | Yes (`W2`, `5571`, `458,549`) |
| `28` | `4` | `9` | `1` | `2` | `5` | `0` / `5` (`1.000`) | `0` / `5` | Yes (`W2`, `4369`, `303,489`) |
| `78` | `5` | `10` | `1` | `3` | `5` | `+1` / `4` (`0.800`) | `+1` / `4` | Yes (`W3`, `6491`, `617,374`) |
| `43` | `5` | `8` | `0` | `3` | `3` | `0` / `3` (`1.000`) | `0` / `3` | Yes (`W2`, `4562`, `326,294`) |

- **Preregistered pooled `hard_ban` recovery (`H1d`):** `79 / 86 = 0.9186` (**SUPPORTED**).
- **Important mechanistic / disclosure notes (exploratory decomposition + P2-2):**
  1. **P2-2 (`hard_ban` keeps Window-1 descendants):** As identified by the independent blind reviewer, `73 / 86` attributed late `U_hard` descendants were constructed in the baseline using *already-admitted Window-1 descendants* of the hub without using the hub itself as a direct parent in Windows 2–6 (`73/73` recovered). Restricting to the **`13`** descendants that directly depend on the hub during Windows 2–6 yields **`6 / 13 = 0.4615`** recovery — still above the `0.25` threshold, though far lower than `0.919` and on a small sample (`n = 13`).
  2. **Why `soft_drop` matched `hard_ban` identically (`79/86`):** All `10/10` deleted hubs were rapidly reconstructed (`9` in `W2`, `1` in `W3`), but each reconstructed entry received the current frontier size `prim_leaves = 9` (instead of original `2..5`). Under `prim_leaves` scheduling, those bucket-`9` reconstructions remained unqueried until `s = 10` in Window 6.

---

## 4. Study E2 — Knowledge Organization & Utilization Overhead

### 4.1 Allocation-matched & storage-charged arms (`<= 1,800,000` strict hard cap)

| Arm | `U_hard` (5 seeds, med) | `U5_a4` med | `beyond_SK7` med | `distinct` med | `compile_allocs` med | `retention_nodes` med | `budget_max` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `LITERAL_PRIMSIZE` (E1) | `[29,28,29,30,29]` (**29**) | `59` | `1,202` | `13,622` | `0` | `27,240` | `1,799,273` |
| `EXEC_PRIMSIZE` (E1) | `[33,33,33,33,35]` (**33**) | `66` | `1,305` | `15,883` | `0` | `382,939` | `1,799,374` |
| `LAZY_EXEC_PRIMSIZE` (`R=2`) | `[32,33,33,33,33]` (**33**) | `65` | `1,292` | `15,506` | `141,944` | **`110,808`** (`−71.1%`) | `1,799,253` |
| `LITERAL_PRIMSIZE_CHARGED` | `[29,28,29,30,29]` (**29**) | `59` | `1,196` | `13,538` | `0` | `27,072` | `1,799,711` |
| `EXEC_PRIMSIZE_CHARGED` | `[32,30,31,31,32]` (**31**) | `62` | `1,274` | `14,766` | `0` | `350,924` | `1,799,622` |
| `LAZY_EXEC_PRIMSIZE_CHARGED` | `[32,32,33,33,32]` (**32**) | `63` | `1,282` | `15,085` | `141,944` | **`109,934`** (`−68.7%`) | `1,798,954` |

- Removing redundant `canon_rules` flipped storage-inclusive compilation from a loss in FKC-030 (`31 < 33`) to a `5/5` win (`H2a`: paired gains `[+3, +2, +2, +1, +3]`, med **`+2`**, exact threshold).
- Reuse-triggered lazy compilation (`R = 2`) compiled only `4,368` derived entries (`~28%` of bank, `0` failures), cut `retention_nodes` by **`70.62%–71.35%`** while paying `141,944` `compile_allocs` inside `exec_allocs`, matched eager `EXEC_PRIMSIZE` (`33` vs `33`, `H2b` **SUPPORTED**), and on the storage-charged budget achieved **`32`** (`+3` over `LITERAL_CHARGED`, `[+3,+4,+4,+3,+3]`, exploratory comparison).

### 4.2 E2b — Interleaved `2.0 s` wall-clock matching (5 paired seeds)

| Arm | `U_hard` (5 seeds, med) | `U5_a4` med | `attempts` med | `exec_allocs` med | `wall_sec` med | `cpu_sec` med |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `PRIM_BFS` | `[2,1,2,4,1]` (**2**) | `32` | `68,096` | `1,119,766` | `2.0006` | `2.0000` |
| `LITERAL_PRIMSIZE` | `[22,23,21,18,23]` (**22**) | `48` | `18,095` | `884,231` | `2.0016` | `2.0000` |
| `EXEC_PRIMSIZE` | `[17,23,21,19,16]` (**19**) | `44` | `15,631` | `574,954` | `2.0079` | `2.0000` |
| `LAZY_EXEC_PRIMSIZE` | `[20,17,21,15,23]` (**20**) | `44` | `16,528` | `576,107` | `2.0003` | `2.0000` |

In pure Python execution, `LITERAL_PRIMSIZE` processes **`~54%` more allocations per second** (`884k` vs `575k`/`576k`) than either eager or lazy compilation, so neither `H2c` nor `H2d` is supported.

---

## 5. Study E3 — Predictors, Adaptive Novelty Feedback, & Recursive Depth

### 5.1 Arm comparison (`<= 1,800,000` allocs, strict hard cap)

| Arm | `U_hard` (5 seeds, med) | `U5_a4` med | `beyond_SK7` med | `rel_ge6` med | `rel_ge8` med | `distinct` med | `attempts` med | `dup` rate | `abs` rate | `retention` med | `canon_allocs` (seed 0) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `EXEC_PRIMSIZE` (E1) | `[33,33,33,33,35]` (**33**) | `66` | `1,305` | `652` | `469` | `15,883` | `40,956` | `0.5864` | `0.0232` | `382,939` | `778,302` |
| `EXEC_UNIFORM` (seed 0) | `[13]` (**13**) | `32` | `235` | `181` | `106` | `6,223` | `13,801` | `0.4509` | `0.0983` | `167,175` | `468,563` |
| `EXEC_OUT_DL` | `[6,6,6,6,6]` (**6**) | `14` | `233` | `2` | `0` | `2,335` | `57,002` | `0.8771` | `0.0820` | `19,739` | `124,468` |
| `EXEC_NOVELTY_VALUE` | `[14,14,13,13,14]` (**14**) | `44` | `737` | `488` | `375` | **`19,288`** | `26,529` | **`0.2492`** | `0.0238` | `504,045` | **`1,222,497`** |
| `EXEC_NOVELTY_SHUFFLED` | `[26,31,21,24,24]` (**24**) | `57` | `861` | `477` | `336` | `12,535` | `32,280` | `0.5784` | `0.0328` | `316,468` | `720,924` |

- **Goodhart / Novelty-Expansion Trap (`H3a` vs `H3b`):**
  - `H3a` confirms raw novelty yield is strongly persistent out-of-time (`rho = +0.913` on `EXEC_UNIFORM`, `+0.396` on `EXEC_PRIMSIZE`, `+0.588` on `LITERAL_PRIMSIZE`).
  - `EXEC_NOVELTY_VALUE` *succeeded* at optimizing raw novelty: it cut `duplicate_rate` to **`24.9%`** (lowest of any unfiltered arm) and admitted **`19,288`** distinct entries (highest of any arm).
  - Yet rewarding raw `p_nov` systematically promoted sprawling bloat generators (`canon_allocs = 1.22M`, `retention = 504k`, `lib_bytes = 1.61 MB`), collapsing compact `U_hard` discovery to **`14`** — **`10` lower than its own shuffled-yield control (`24`)** and **`19` lower than fixed `EXEC_PRIMSIZE` (`33`)**.
  - This confirms a sharp empirical dissociation: **raw generative novelty is NOT equivalent to developmental value for compact canonical discovery.**

### 5.2 Complete `D2` Spearman matrix highlights (`10 × 5 = 50` cells × `4` arms, `0` omitted)

Full matrices are stored inside `results/run.zip` (`e3.json`). Key `both_active_cohort` & target correlations:

| Arm (cohort `n` / `early_n`, `early_irrel`) | `rho(early_nov, late_rate)` | `rho(dl, late_rate)` | `rho(early_nov, desc_u_hard)` | `rho(early_left, desc_u_hard)` | `rho(dl, desc_u_hard)` | `rho(prim_leaves, desc_u_hard)` | `rho(is_rel, desc_u_hard)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `EXEC_UNIFORM` (`94` / `4,270`, `0.256`) | **`+0.9133`** | `+0.2913` | `−0.0680` | `−0.0383` | `−0.0649` | `−0.0732` | `−0.0118` |
| `EXEC_PRIMSIZE_seed0` (`886` / `7,521`, `0.262`) | `+0.3960` | `+0.0955` | `+0.0098` | `+0.0517` | `−0.1024` | `−0.1034` | `+0.0010` |
| `LITERAL_PRIMSIZE_seed0` (`1,153` / `6,523`, `0.287`) | `+0.5877` | `+0.2698` | `−0.0327` | `+0.0513` | `−0.0927` | `−0.1059` | `+0.0129` |
| `EXEC_OUT_DL_seed0` (`1,244` / `1,392`, `0.864`) | `−0.3238` | `+0.2217` | `+0.0328` | `+0.3312` | `−0.0833` | `−0.1078` | `+0.1340` |

### 5.3 Stage-2 frozen transfer probe (`H3c`, `<= 300,000` allocs from exact W6 state)

Across all 5 seeds, `FROZEN_W6_FULL` (bank `15,778–16,026`) and `FROZEN_W6_EARLY_ONLY` (bank `6,597–9,456`) gave **identical** outputs:
- `new_proper_beyond_sk7`: `[54, 100, 42, 128, 101]` (`late_parent = 0` in every seed)
- `new_u_hard`: `[3, 2, 5, 2, 1]` (`late_parent = 0` in every seed)
- `attempts`: `[2,082, 14,623, 3,975, 15,486, 15,250]`, `skipped_already_tried = 39,596` (all pairs with `sum <= 9`).
- **Mechanism (P2-1):** At the end of `W3`, `EXEC_PRIMSIZE` sits at `min_incomplete_sum = 9`; at `W6`, `min_incomplete_sum = 10`. Every `W4–W6` entry has `prim_leaves in {9, 10}` and sits *behind* `W2–W3` entries inside `buckets[9]` in FIFO `eid` order, so `300,000` allocs exhaust at `sum = 10` before any `W4–W6` entry is reached. **Frozen verdict is `NOT_SUPPORTED`, but this test is frontier-masked and does not falsify Stage-2 causal transfer.**

### 5.4 `D3` recursive depth profile (seed `31121`)

| Arm | `U_hard` | `beyond_SK7` | `max_pl` (all/uh) | `dag_depth` (all/uh) | `cw_chain` (all/uh) | `geom_cw` (all/uh) | `bsk7_chain` (dir) | `uh_chain` (dir) | `uh_parents` / `edges` | `reuse_uh` med (`>1` frac) |
| --- | ---: | ---: | --- | --- | --- | --- | --- | --- | --- | --- |
| `LITERAL_PRIMSIZE` | `29` | `631` | `9 / 9` | `8 / 8` | `2 / 1` | `3 / 3` | `1` (`1`) | `0` (`0`) | `0 / 0` | `1.00` (`0.310`) |
| `EXEC_PRIMSIZE` | `33` | `1,299` | `10 / 9` | `8 / 8` | `2 / 1` | `3 / 3` | `1` (`1`) | `1` (`1`) | `1 / 1` | `1.00` (`0.273`) |
| `EXEC_UNIFORM` | `13` | `235` | `15 / 12` | `4 / 4` | `1 / 1` | `1 / 1` | `0` (`0`) | `0` (`0`) | `0 / 0` | `1.14` (`0.846`) |
| `EXEC_OUT_DL` | `6` | `224` | `41 / 21` | `12 / 7` | `3 / 1` | `5 / 2` | `6` (`6`) | `1` (`1`) | `1 / 3` | `2.33` (`1.000`) |
| `EXEC_NOVELTY_VALUE` | `14` | `752` | `13 / 11` | `7 / 7` | `1 / 1` | `2 / 2` | `0` (`0`) | `0` (`0`) | `0 / 0` | `1.00` (`0.286`) |
| `EXEC_NOVELTY_SHUFFLED` | `26` | `797` | `13 / 12` | `10 / 8` | `3 / 2` | `5 / 3` | `2` (`2`) | `1` (`1`) | `1 / 1` | `1.00` (`0.423`) |

Geometric allocation windows (`geom_cw`) confirm that uniform-window `cw_chain = 1` on `PRIMSIZE` partially reflects coarse uniform slicing (`geom_cw = 3` on `U_hard`), while window-invariant `bsk7_chain` rises from `0` (`EXEC_UNIFORM`, `EXEC_NOVELTY_VALUE`) to `1` (`PRIMSIZE`, `691` depth-1 entries on `EXEC`), `2` (`SHUFFLED`, `27` depth-2 entries), and `6` (`OUT_DL`, narrow/deep variable-dropping chain).

### 5.5 `D4` classic combinators (`EVALUATOR_ONLY`, strictly exploratory, 20 targets)

- Counts (`seed 31121`): `EXEC_NOVELTY_SHUFFLED` **`15/20`** (sole arm finding `C` flip, `B1` blackbird, and `L` lark), `PRIM_BFS` `12/20`, `LITERAL_PRIMSIZE` `12/20`, `EXEC_PRIMSIZE` `12/20`, `EXEC_NOVELTY_VALUE` `12/20`, `EXEC_UNIFORM` `11/20`, `EXEC_OUT_DL` `7/20`. None found `V`, `c3`, `c4`, `F`, or `U`.

---

## 6. Confirmatory vs exploratory boundary & disclosures

- **Confirmatory (preregistered before code):** The 11 verdicts `H1a`–`H3c` in Section 1, frozen once at commit `b971213`.
- **Exploratory / post-hoc:**
  - `LAZY_EXEC_PRIMSIZE_CHARGED` (`32`) vs `LITERAL_CHARGED` (`29`) and `EXEC_CHARGED` (`31`).
  - `EXEC_DL_CAP10` frontier doubling (`max_pl = 20`) and deep-metric collapse (`rel_ge6` `−90.6%`, `rel_ge8` `−98.3%`).
  - `soft_drop` reconstruction frontier-size trapping (`prim_leaves = 9`).
  - Reviewer's direct-parent decomposition of `H1d` (`6/13 = 0.4615`).
  - `D4` classic combinator inventory (`EXEC_NOVELTY_SHUFFLED` `15/20`).
  - These findings do **not** alter any frozen verdict and must not be interpreted as a general rejection of MDL or fixed learning criteria.
- **Disclosed P2 findings (`2`) & P3 notes (`9`):**
  - **P2-1:** `H3c` frozen transfer probe was frontier-masked under `prim_leaves` FIFO-within-bucket scheduling (`late_parent = 0` in all 5 seeds).
  - **P2-2:** `H1d` `hard_ban` bans only the hub ID, leaving its Window-1 descendants active (`73/86` indirect; `6/13 = 0.4615` direct-dependent recovery).
  - **P3 (summary; full details in [REVIEW_RECORD.md](REVIEW_RECORD.md)):** `H2a` sits at exact threshold (`med = +2`, one seed `+1`); `H1b` `"compact U_hard"` wording vs `dl=11` non-circular crediting (verdict invariant across definitions); `107/350` `U_hard` targets have `dl=11` (all arity-4); `H1c` matched controls selected on outcome (`late_u_hard_desc == 0`) with lower overall productivity (`4,996` vs `22,546` total late descendants on seed `31121`) and `0`-cost skipped pairs; `H3a` cohort is `n = 94/4,270` (all W1 eids `2–95`); unregistered cold-start key `2 * prim_leaves` for `W2+` entries in `NOVELTY_VALUE`/`SHUFFLED` (identical in both); `LAZY` can skip `1` popped pair when a compile triggers a window stop; `E2b` `idx % 4` rotation over 5 seeds repeats one order and deadline polling intervals differ (`16` vs `32`, max `2.0864 s`); `verify.py` did not re-check `code_or_registry_dirty` or code hashes (verified manually by reviewer) and `PRIM_BFS` omits `sched_ops`.

[Execution state](EXECUTION_STATE.md) · [Review record](REVIEW_RECORD.md) · [Handoff](RESUME_HANDOFF.md) · [Checksums](results/SHA256SUMS) · [Registration hashes](registry/REGISTRATION_SHA256SUMS)
