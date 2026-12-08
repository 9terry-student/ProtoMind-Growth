# FKC-035 Results — Autonomous Knowledge Expansion (Pure `{S, K}`)

- **Status:** Confirmatory run completed (`273.2111s`, `n = 7` fresh prime seeds), prior-phase regressions passed (`fkc034`–`fkc028` + `pytest fkc002` `18 passed`, all exit `0`), blind-reviewed (`PASS_WITH_DISCLOSURES`: `0` CRITICAL, `2` MAJOR [`M1`, `M2`], `5` MINOR, `8` DISCLOSURES). Frozen `fkc035.verify` exits `1` strictly due to `M1` (`E3c simplification semantic failures: 2` — two non-normalizing random open test expressions timing out under normal-form comparison while the applied laws are sound). Finalized for commit, GitHub push, and Google Drive preservation with frozen code `6a26484` preserved verbatim.
- **Branch:** `research/protomind-fkc-035-autonomous-knowledge-expansion`
- **Parent phase (unmodified):** `FKC-034` final commit `46b2d16382e6f200e9437c6997111847cb4c1317` (frozen code `9b06f2cb45dacc36e9a9a651c44c97c80d50dfe9`; `fkc034/results/run.zip` SHA-256 `be36b0185ff55458b9865c377f4629c56b668f56bf22f84dfb3d4ffbdeb195d0`, `167,544` B)
- **Inspiration reference:** Ota, Osa, and Harada (2026), *Self-Supervised Theorem Discovery in a Formal Axiomatic System* (`arXiv:2606.28747`), adapted into a zero-gradient, CPU-only, formally verified dual-world `{S, K}` architecture without reproducing its neural model.
- **Prospective registration commit:** `b0355e7b616db162aaafd2710e4fdf18407834db` (locked before `.py` implementation)
- **Frozen code commit:** `6a26484f81026562682ab2de8e952c994f858476` (`code_or_registry_dirty: false`)
- **Compute / Foundation:** Pure `{S, K}` combinatory logic (Curry–Howard `IPC(→)` `{K, S, MP}` stack machine + untyped `{K, S, APP}` `λβη` stack machine), CPU only, `0` GPU, `0` gradient. Total wall time `273.2111s` (`panels=0.7848s`, `E1=127.0795s`, `E2=97.4672s`, `E3=47.0801s`, `indep_audit=0.6470s`).
- **Environment:** `Windows-11-10.0.26300-SP0`, Python `3.13.2`, archive mtime `2026-12-08T14:12:44Z`.
- **Archive hashes (`fkc035/results/SHA256SUMS`):**
  - `3d87019c1ea3f6f0229a51a86d16c52b695065936630e3f3f9e89b1e9d6cf37b  run.zip` (`143,663` B; `e1.json` `601,908` B, `e2.json` `388,266` B, `e3.json` `808,716` B)
  - `1111de5e14186f90f36e8762424bbc3bbf67bd8c0ccf29ba0e4f753bcec4b8df  summary.json` (`17,338` B, strict RFC 8259 JSON with `allow_nan=False`)
- **Non-retroactive freeze:** All nine frozen verdicts (`4 SUPPORTED / 5 NOT_SUPPORTED / 0 UNINFORMATIVE`), frozen code `6a26484`, frozen registry `b0355e7`, `fkc035.verify` exit `1` on `M1`, and all blind-review disclosures are preserved verbatim without modification. Prior phases `FKC-001` through `FKC-034` were untouched (`git diff --stat 46b2d16 6a26484` covers only 13 files under `fkc035/`, `4,141` insertions).

---

## 1. Frozen Confirmatory Verdicts (`4 SUPPORTED / 5 NOT_SUPPORTED / 0 UNINFORMATIVE`)

Seeds across `E1`, `E2`, and `E3`: `[35107, 35111, 35117, 35129, 35141, 35149, 35153]` (`n = 7`, excluded pilot seed `35001`). Primary statistics are paired differences (`treat - ctrl`) with exact one-sided Wilcoxon signed-rank tests (`p <= 0.015625` threshold; minimum possible `p = 1/128 = 0.0078125`).

| ID | Hypothesis | Frozen Verdict | Decisive Evidence (per seed, `[35107..35153]`) | Key Disclosure / Failure Reason |
|---|---|---|---|---|
| `H1a` | `sound_multigen_ipc_expansion` | **SUPPORTED** | `1,176/1,176` lemmas verified (`0` fail); `5/5` monotone transitions on `7/7` seeds; `LOW mg_b7 = [165, 419, 351, 668, 448, 181, 257]` vs `NO_REUSE_SHORT = [0..0]` and `NO_REUSE_LONG = [48, 53, 58, 48, 49, 53, 55]` (`Δ = [117, 366, 293, 620, 399, 128, 202]`, med `293`, `p = 0.0078125`) | `NO_REUSE_SHORT` is `0` by construction (≤5 leaves). Holds under strict non-subsumption (`Δ = [117, 362, 288, 610, 400, 138, 207]`). IPC neg-ctrl is trivial (Minor). |
| `H1b` | `hindsight_goal_conditioning_causality` | **NOT_SUPPORTED** | Reprovability beats `SHUF_GOAL` (`7/7`, `p = 0.0078125`) and `RAND_POL` (`7/7`, `p = 0.0078125`); `LOW - RAND_POL mg_b7 = [32, 169, 222, 299, 111, 37, 27]` (med `111`, `p = 0.0078125`) | Fails `LOW - RAND_POL >= 50` in `>= 6/7` seeds (only **`4/7`** seeds pass: `35111, 35117, 35129, 35141`). Diagnostic `SHUF_GOAL` exceeds `LOW` on **`4/7`** seeds (`Δ = [-80, 109, 67, 372, -423, -62, -495]`). |
| `H1c` | `extraction_criterion_generality_and_low_reprov` | **NOT_SUPPORTED** | `LOW - RAND_LEMMA = [97, 349, 41, 539, 388, 7, -1]` (med `97`, `p = 0.015625`); `LOW - HIGH_REPROV = [-91, 129, -329, 360, -119, -458, -312]` (med `-119`, `p = 0.8125`) | Falsifies paper-style low-reprovability criterion here: `>= 100` vs `RAND_LEMMA` passes on only **`3/7`** seeds, and reversed **`HIGH_REPROV` beats `LOW` on `5/7` seeds**. |
| `H2a` | `sound_untyped_structural_reach_beyond_typed` | **SUPPORTED** | `1,812/1,812` DAG nodes verified (`0` fail), `0` dangling hits; `SK_COMPACT_REL u_hard = [19, 23, 24, 23, 19, 22, 19]` vs `SK_NO_REUSE_LONG = [5, 4, 4, 4, 4, 4, 4]` (`Δ = [14, 19, 20, 19, 15, 18, 15]`, med `18`, `p = 0.0078125`); untypable `u_hard = [11, 18, 14, 15, 9, 14, 12]` | **MAJOR M2:** frozen `SK_NO_REUSE_LONG` hit the registered `2,500` ep/gen cap (`217k–271k` of `600k` allocs). Post-hoc uncapped diagnostic (`599k` allocs, `1.07–1.35M` steps) yields `u_hard = [10, 9, 10, 8, 9, 9, 10]`, so `H2a` still passes (`Δ = [9, 14, 14, 15, 10, 13, 9]`, `p = 0.0078125`). |
| `H2b` | `extraction_inversion_compact_beats_low_reprov_untyped` | **SUPPORTED** | `COMPACT u_hard = [19..24]` vs `LOW_REPROV_REL = [0, 2, 0, 1, 0, 1, 3]` (`Δ = [19, 21, 24, 22, 19, 21, 16]`, med `21`, `p = 0.0078125`) and `RAND_LEMMA = [1, 1, 4, 0, 0, 2, 0]` (`Δ = [18, 22, 20, 23, 19, 20, 19]`, med `20`, `p = 0.0078125`) | Clean contrast is vs `LOW_REPROV_REL` (same relevance filter); `RAND_LEMMA` omits relevance filter (aligns with `u_ext` definition, disclosed). |
| `H2c` | `untyped_hindsight_policy_causality` | **NOT_SUPPORTED** | Reprovability beats `SHUF_GOAL` and `RAND_POL` (`7/7`, `p = 0.0078125` each); `COMPACT - RAND_POL u_hard = [14, 3, 3, 6, -2, 7, -3]` (med `3`, `p = 0.0625`) | Fails `u_hard` legs vs `RAND_POL`: `>= 2` passes on `5/7` seeds (requires `>= 6/7`) and `p = 0.0625 > 0.015625`. Diagnostic `SHUF_GOAL u_hard = [15, 18, 23, 24, 20, 23, 24]`. |
| `H3a` | `sound_strict_dxd_multivar_laws` | **NOT_SUPPORTED** | `3,346/3,346` `T_min` laws verified (`0` fail, `0` primitive `K`/`S` atoms); ground-sub `0 / 18,660` mismatches; `COMPACT t_min = [77, 94, 70, 100, 71, 100, 83]`, `ge2var = [3, 20, 20, 24, 20, 24, 23]` vs `RAND_LEMMA t_min = [323, 300, 455, 364, 588, 404, 264]` (`Δ = [-246..-181]`, `p = 1.0`) | Fails solely because raw `T_min` count is higher for `RAND_LEMMA`, inflated by degenerate variable-dropping laws (`39–101` vs `0–3` for `COMPACT`). Raw law count does not discriminate quality. |
| `H3b` | `external_naive_solver_transfer_both_worlds` | **SUPPORTED** | IPC `WITH_LOW_REPROV = [81, 158, 165, 254, 174, 105, 112]` vs `PRIM = [0..0]` and `RAND = [41, 36, 141, 38, 33, 54, 72]` (`p = 0.0078125` both); SK `WITH_COMPACT = [9, 10, 6, 9, 12, 10, 8]` vs `PRIM = [0..0]` and `RAND = [0, 1, 2, 0, 0, 1, 0]` (`p = 0.0078125` both) | `PRIMITIVE_ONLY` is `0` by construction (horizon 7). Passes strictly even when excluding supplied lemmas (`IPC newly_composed = [79..247]`, `SK newly_composed = [4..11]`). |
| `H3c` | `decoupled_dxd_simplification_and_lossless_consolidation` | **NOT_SUPPORTED** | `t_min_simplified = t_full_simplified = [4, 6, 1, 1, 2, 2, 5]` / `250` (`retention = 1.0` on `7/7` seeds); `shuffled_ctrl = [0..0]`; `19/21` independent `λβη` checks `ok`, `2` `lhs_timeout` | Fails threshold (`1–6 < 25` and `< 20` vs null) AND fails `indep_simplification_mismatches == 0` because of **MAJOR M1** (`2` non-normalizing expressions in seeds `35111`, `35153`). |

---

## 2. Study E1 — Curry–Howard `IPC(→)` `{K, S, MP}` Stack Machine (`6` gens, `28` lemmas, `82,944` step budget)

Reference panels (`EVALUATOR_ONLY`, never exposed to learners): `raw_ipc_7 = 893` (`385` most-general; by primitive leaves 1→7: `2, 6, 16, 45, 117, 316, 893`), `u_ext_types = 242`, `u_hard_types = 229`, `ipc_hard_ns = 203`, `ipc_u5_ns = 465`, `ipc_bench_ns = 662`.

### 2.1 Final `mg_beyond_raw7` Across All 8 Arms (`n = 7` seeds)

| Arm | `mg_beyond_raw7` (`[35107..35153]`) | Mean | Median | `mean_reprov` range | Notes |
|---|---|---|---|---|---|
| `SELF_SUP_HIGH_REPROV` | `[256, 290, 680, 308, 567, 639, 569]` | `472.7` | `567` | `0.0179–0.0218` | Highest `mg_b7` overall; beats `LOW` on `5/7` seeds (`H1c` falsified) |
| `SHUF_GOAL_LOW_REPROV` | `[245, 310, 284, 296, 871, 243, 752]` | `428.7` | `296` | `0.0080–0.0118` | Lower reprovability than `LOW` (`7/7`), higher `mg_b7` on `4/7` seeds |
| `SELF_SUP_LOW_REPROV` | `[165, 419, 351, 668, 448, 181, 257]` | `355.6` | `351` | `0.0161–0.0215` | Primary treatment; `5/5` monotone gen transitions on `7/7` seeds; `ipc_hard_ns_exact = [0,1,1,6,1,2,0]` |
| `RAND_POL_LOW_REPROV` | `[133, 250, 129, 369, 337, 144, 230]` | `227.4` | `230` | `0.0078–0.0113` | `LOW - RAND_POL >= 50` on `4/7` seeds only (`H1b` fails) |
| `SELF_SUP_COMPACT_MG` | `[209, 127, 164, 202, 139, 155, 157]` | `164.7` | `157` | — | Low variance; fewer `unique_mp_calls` (`3,948–4,932` vs `5,734–9,921` for `LOW`) |
| `SELF_SUP_RAND_LEMMA` | `[68, 70, 310, 129, 60, 174, 258]` | `152.7` | `129` | — | `LOW - RAND_LEMMA >= 100` on `3/7` seeds (`p = 0.015625`) |
| `NO_REUSE_LONG` | `[48, 53, 58, 48, 49, 53, 55]` | `52.0` | `53` | — | Horizon `19`, `121` eps/iter; matched stack steps (`78.0k–78.5k` vs `LOW` `71.7k–77.3k`), fewer unique MP calls (`~2.2k`) |
| `NO_REUSE_SHORT` | `[0, 0, 0, 0, 0, 0, 0]` | `0.0` | `0` | — | Horizon `9` (≤5 leaves); `0` by construction vs `RawIPC_{<=7}` |

### 2.2 Generation-by-Generation `mg_beyond_raw7` Trajectory (Seed `35107`)

| Arm | `G1` | `G2` | `G3` | `G4` | `G5` | `G6` |
|---|---|---|---|---|---|---|
| `SELF_SUP_LOW_REPROV` | `0` | `36` | `72` | `107` | `135` | `165` |
| `SELF_SUP_HIGH_REPROV` | `0` | `38` | `76` | `133` | `199` | `256` |
| `SELF_SUP_COMPACT_MG` | `0` | `16` | `58` | `137` | `157` | `209` |
| `NO_REUSE_LONG` | `11` | `19` | `24` | `29` | `37` | `48` |

### 2.3 Sample Independently Verified `IPC(→)` Lemmas (`SELF_SUP_LOW_REPROV`, Seed `35107`)

All `1,176` extracted lemmas (`6` expanding arms × `7` seeds × `28` lemmas) replayed down to primitive `{K, S, MP}` via standalone `indep_verify.py` (`0` failures):

- `L0` (`G1`, `depth=0`, `4` leaves, `prim_rpn_len=7`): `((A -> B) -> A) -> (A -> B) -> C -> B` (`["K","K","MP","S","MP","S","MP"]`)
- `L4` (`G1`, `depth=0`, `5` leaves, `prim_rpn_len=9`): `(A -> ((B -> C -> D) -> (B -> C) -> B -> D) -> E) -> A -> E`
- `L16` (`G3`, `depth=0`, `3` leaves, `prim_rpn_len=5`): `(A -> B -> C -> D) -> A -> (B -> C) -> B -> D` (`["S","K","MP","S","MP"]`)
- `L27` (`G5`, `depth=4`, `19` leaves, `prim_rpn_len=37`): `((A -> B -> C -> B) -> D) -> D` (`["K","L17","MP"]`)

---

## 3. Study E2 — Untyped `{K, S, APP}` Stack Machine (`6` gens, `28` lemmas, `600k` alloc cap)

Reference panels (`EVALUATOR_ONLY`): `u_core = 267`, `u_ext = 375`, `raw_sk_7 = 1,261`, `u_hard = 350` (`230` simply typable, `120` simply untypable; verified by independent type inference), `u5_a3 = 2,459`. `dangling_hits = 0` on every arm and seed; `1,812/1,812` archived DAG nodes re-normalized via standalone de Bruijn `λβη` normalizer (`0` failures).

### 3.1 Final `u_hard` & Untypable Reach Across All 6 Arms (`n = 7` seeds)

| Arm | `u_hard` (`[35107..35153]`) | `u_hard_untypable` | `exec_allocs` range | `mean_reprov` range |
|---|---|---|---|---|
| `SK_COMPACT_REL` | `[19, 23, 24, 23, 19, 22, 19]` | `[11, 18, 14, 15, 9, 14, 12]` | `598,815–599,887` | `0.0107–0.0145` |
| `SK_SHUF_GOAL` | `[15, 18, 23, 24, 20, 23, 24]` | `[9, 11, 15, 17, 12, 15, 14]` | `598,813–599,565` | `0.0059–0.0087` |
| `SK_RAND_POL` | `[5, 20, 21, 17, 21, 15, 22]` | `[5, 11, 14, 9, 13, 9, 15]` | `598,812–599,721` | `0.0068–0.0095` |
| `SK_NO_REUSE_LONG` *(frozen, capped)* | `[5, 4, 4, 4, 4, 4, 4]` | `[3, 3, 3, 4, 4, 3, 4]` | **`217,291–270,804`** *(M2)* | `0.0061–0.0077` |
| `SK_LOW_REPROV_REL` | `[0, 2, 0, 1, 0, 1, 3]` | `[0, 2, 0, 0, 0, 1, 3]` | `598,898–599,965` | — |
| `SK_RAND_LEMMA` | `[1, 1, 4, 0, 0, 2, 0]` | `[1, 0, 4, 0, 0, 2, 0]` | `598,848–599,635` | — |

Key inversion vs `arXiv:2606.28747`: in untyped `{S, K}`, compactness + relevance extraction (`SK_COMPACT_REL`, `19–24`) crushes low-reprovability extraction (`SK_LOW_REPROV_REL`, `0–3`), because low-reprovability selects bloated or hard-to-compose combinators that consume reduction allocations without generating compact new reach.

Seed `35107` `SK_COMPACT_REL` `u_hard` trajectory (`G1`–`G6`): `[0, 12, 14, 15, 16, 19]`. Sample strictly untypable `u_hard` combinators discovered on seed `35107` (`11` total, outside `IPC(→)`): `λ².(x1 (x0 x0))`, `λ².(x0 (x1 x1))`, `λ¹.(x0 (x0 x0))`, `λ¹.((x0 x0) (x0 x0))`, `λ³.((x0 x0) (x1 x2))`.

### 3.2 Post-Hoc Diagnostic for `MAJOR M2` — Uncapped `SK_NO_REUSE_LONG` at Full `600k` `exec_allocs`

*Clearly labeled post-hoc diagnostic (read-only scratch copy with `max_eps_per_gen = 10^9`; frozen `6a26484` code, archive, and verdict untouched; total wall `242.03s`).*

| Seed | Frozen Capped `u_hard` (`allocs`) | Uncapped `u_hard` (`untyp`) | Uncapped `exec_allocs` | Episodes | Stack Steps | Wall (s) | `COMPACT - Uncapped` |
|---|---|---|---|---|---|---|---|
| `35107` | `5` (`262,504`) | `10` (`8`) | `598,829` | `66,430` | `1,127,929` | `32.30` | **`+9`** |
| `35111` | `4` (`233,417`) | `9` (`7`) | `598,920` | `76,235` | `1,294,359` | `38.28` | **`+14`** |
| `35117` | `4` (`232,781`) | `10` (`6`) | `598,806` | `63,403` | `1,076,499` | `32.51` | **`+14`** |
| `35129` | `4` (`270,804`) | `8` (`7`) | `598,818` | `65,333` | `1,109,211` | `32.12` | **`+15`** |
| `35141` | `4` (`258,745`) | `9` (`6`) | `599,259` | `73,111` | `1,241,395` | `35.88` | **`+10`** |
| `35149` | `4` (`217,291`) | `9` (`5`) | `598,813` | `79,433` | `1,348,639` | `39.67` | **`+13`** |
| `35153` | `4` (`266,182`) | `10` (`5`) | `599,158` | `62,924` | `1,068,334` | `31.28` | **`+9`** |

Removing the episode cap doubles `SK_NO_REUSE_LONG` `u_hard` (`4–5` → `8–10`) while executing `1.07M–1.35M` stack steps (~`20×` `SK_COMPACT_REL`'s `51k–61k`). Nevertheless, `SK_COMPACT_REL` still dominates on **`7/7` seeds** (`Δ = [9, 14, 14, 15, 10, 13, 9]`, median `13`, all `>= 9` vs registered `>= 5`; exact one-sided Wilcoxon `p = 0.0078125`, `W+ = 28.0`).

---

## 4. Study E3 — Strict `derived × derived` Laws, External Solver Transfer & Decoupled Simplification

### 4.1 E3a — Strict `derived × derived` Equational Laws (Zero Primitive `K`/`S` Atoms)

Every archived `T_min` law across all 3 arms (`595 + 53 + 2,698 = 3,346` laws) passed independent de Bruijn `λβη` verification (`0` failures, `0` primitive `K`/`S` atoms). Bank-wide ground-substitution recorded **`0 / 18,660` mismatches** (`SK_COMPACT_REL`: `316–510` checked, `64–104` undecided per seed; `weak_undecided = 0`).

| Arm | `t_full` | `t_min` | `ge2var` | `3var_min` | `var_dropping` (`t_min`) | `weak` / `eta` (`SK_COMPACT_REL`) |
|---|---|---|---|---|---|---|
| `SK_COMPACT_REL` | `[82, 102, 77, 108, 78, 108, 92]` | `[77, 94, 70, 100, 71, 100, 83]` | `[3, 20, 20, 24, 20, 24, 23]` | `[1, 1, 1, 1, 1, 1, 1]` | `[2, 0, 0, 3, 0, 3, 3]` | weak `[40,50,42,65,38,65,52]` / eta `[37,44,28,35,33,35,31]` |
| `SK_LOW_REPROV_REL` | — | `[6, 5, 8, 7, 3, 12, 12]` | `[2, 0, 1, 2, 0, 0, 0]` | `[0, 0, 1, 1, 0, 0, 0]` | `[0, 0, 0, 0, 0, 0, 0]` | — |
| `SK_RAND_LEMMA` | — | `[323, 300, 455, 364, 588, 404, 264]` | `[139, 124, 199, 191, 211, 199, 51]` | `[36, 12, 12, 12, 24, 24, 12]` | **`[60, 73, 101, 94, 86, 101, 39]`** | — |
| `SHUFFLED_RHS_CONTROL` | `[0..0]` (`77–107` tried) | `[0, 0, 0, 0, 0, 0, 0]` | `[0..0]` | `[0..0]` | `[0..0]` | `0` undecided |

Sample verified `SK_COMPACT_REL` strict `d×d` laws from seed `35107`:
- `(L8/M[a=1] (L16/e966[a=2] x0)) -> x0` (`1-var`, `weak`, all vars retained)
- `(L9/e144[a=1] (L24/T[a=2] x0)) -> x0` (`1-var`, `weak`, all vars retained)
- `(L9/e144[a=1] (L5/B[a=3] x0)) -> x0` (`1-var`, `extensional_eta`, all vars retained)
- `(L12/e198[a=2] (L23/L[a=2] x0)) -> x0` (`1-var`, `extensional_eta`, all vars retained)
- `((L16/e966[a=2] x0) (L2/e15[a=2] x1)) -> x0` (`2-var`, `weak`, var-dropping)
- **`((L5/B[a=3] ((L5/B[a=3] x0) x1)) x2) -> ((L5/B[a=3] x0) ((L5/B[a=3] x1) x2))`** (`3-var`, `extensional_eta`, all vars retained — **exact associativity of function composition `B`**, autonomously synthesized with zero `K`/`S` atoms)

### 4.2 E3b — Transfer to Independent Unguided Random-Stack Solver (`horizon = 7`, Zero Policy Access)

| World / Condition | Primary Reach (`[35107..35153]`) | Newly Composed (excl. supplied lemmas) | Paired `Δ` vs `RAND` (`p`) |
|---|---|---|---|
| **IPC** `PRIMITIVE_ONLY` | `[0, 0, 0, 0, 0, 0, 0]` | `[0..0]` | *(zero by construction)* |
| **IPC** `WITH_LOW_REPROV_LEMMAS` | **`[81, 158, 165, 254, 174, 105, 112]`** | `[79, 150, 158, 247, 168, 101, 110]` | `[40, 122, 24, 216, 141, 51, 40]` (`p = 0.0078125`) |
| **IPC** `WITH_COMPACT_LEMMAS` *(diag)* | `[93, 83, 86, 110, 80, 80, 75]` | — | — |
| **IPC** `WITH_RAND_LEMMAS` | `[41, 36, 141, 38, 33, 54, 72]` | — | baseline |
| **SK** `PRIMITIVE_ONLY` | `[0, 0, 0, 0, 0, 0, 0]` | `[0..0]` | *(zero by construction)* |
| **SK** `WITH_COMPACT_REL_LEMMAS` | **`[9, 10, 6, 9, 12, 10, 8]`** | `[6, 8, 4, 7, 11, 8, 7]` | `[9, 9, 4, 9, 12, 9, 8]` (`p = 0.0078125`) |
| **SK** `WITH_LOW_REPROV_LEMMAS` *(diag)* | `[0, 1, 0, 1, 0, 1, 2]` | — | — |
| **SK** `WITH_RAND_LEMMAS` | `[0, 1, 2, 0, 0, 1, 0]` | — | baseline |

### 4.3 E3c — Decoupled Simplification on Novel Open `d×d` Expressions (`250` exprs/seed)

- Simplified counts (`T_min` = `T_full` on all 7 seeds, lossless retention `1.0` everywhere): `[4, 6, 1, 1, 2, 2, 5]` (`21` total across `1,750` random expressions; `SHUFFLED_RHS_CONTROL = [0..0]`).
- Independent `λβη` normal-form check: **`19 / 21` (`90.5%`) passed**, **`2` `lhs_timeout`** (`MAJOR M1` — sound `weak` laws applied inside non-normalizing random open expressions):
  1. **Seed `35111`:** `((L8 (L10 L11)) x0) -> ((L8 L11) x0)` via verified `weak` law `(L8/M[a=1] (L10/T[a=2] x0)) -> (L8/M[a=1] x0)` (`L8 = λx.xx`, `L10 = T = λab.ba`, `L11 = λx.xxx`; `L11 L11 -> L11 L11 L11 -> …` has no head normal form).
  2. **Seed `35153`:** `(((L10 L20) (L4 L1)) (x1 L1)) -> (((L4 L1) L20) (x1 L1))` via verified `weak` law `((L10/T[a=2] x0) (L4/e79[a=1] x1)) -> ((L4/e79[a=1] x1) x0)` (both sides diverge; hits `RecursionError` at `~60k` / `~210k` steps even under `10^6`-step budget).

---

## 5. Provenance, Substantive Takeaways & Key Disclosures

- **Provenance:** `{K, S}`, binary application, Hindley–Milner MP unification, `eval_demand`, stack-machine rules, zero-gradient hierarchical backoff policy, generality/reprovability/compactness/relevance selectors, `d×d` law schemas, and lossless backward subsumption = `HUMAN_SPECIFIED_PRIOR`. Self-generated rollouts, hindsight goal buffers, `1,176` `IPC(→)` lemmas, `1,812` `{K, S}` DAG nodes, `3,346` strict `d×d` laws, and simplifications = `PROTOMIND_CORE_GENERATED` (fixed learning rule; no self-modification of the learner). `RawIPC_{<=7}`, `IPC_HARD_NS`, `IPC_BENCH_NS`, `U_core`, `U_ext`, `U_hard`, `U5_a3`, `RawSK_{<=7}`, typability split, and `CLASSIC_20` names = `EVALUATOR_ONLY`.
- **Non-independence:** `E1`, `E2`, and `E3` share the same 7 prime seeds; `E3` consumes frozen `E1`/`E2` libraries; no multiplicity correction across the 9 hypotheses (each is a conservative conjunction of checks).
- **What actually drove expansion in `FKC-035`:**
  1. **Action-space reuse of valid extracted lemmas** strongly drives expansion and independent solver transfer in **both** worlds (`H1a`, `H2a`, `H3b` all `p = 0.0078125`).
  2. **Goal-conditioned hindsight policy improves reprovability** (`7/7` in both `E1` and `E2`, `p = 0.0078125`), **but does not reliably beat shuffled-goal or random-policy exploration on expansion volume** (`H1b`, `H2c` `NOT_SUPPORTED`).
  3. **Optimal extraction criterion is domain-dependent and falsifies universal low-reprovability:** in `IPC(→)`, `HIGH_REPROV` beats `LOW_REPROV` on `5/7` seeds (`H1c` `NOT_SUPPORTED`); in untyped `{S, K}`, `COMPACT_REL` crushes `LOW_REPROV_REL` (`19–24` vs `0–3`, `H2b` `SUPPORTED`).
  4. **Raw strict `d×d` law count rewards variable-dropping degeneracies** (`H3a` `NOT_SUPPORTED`), while random composite expressions rarely match narrow schemas (`1–6 / 250`) and can diverge (`H3c` `NOT_SUPPORTED`, `M1`).
- **Full disclosures:** See `fkc035/REVIEW_RECORD.md` for all `2` MAJOR, `5` MINOR, and `8` DISCLOSURE items verbatim.
