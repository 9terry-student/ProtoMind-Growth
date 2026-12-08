# FKC-034 Results — Autonomous Knowledge Development (Pure `{S, K}`)

- **Status:** Confirmatory run completed, verified (`CLEAN_EXACT`), blind-reviewed (`PASS_WITH_DISCLOSURES`: P0 `0`, P1 `0`, P2 `5`, P3 `10`). Awaiting user confirmation for final documentation/results commit, GitHub push, and Google Drive preservation.
- **Branch:** `research/protomind-fkc-034-autonomous-knowledge-development`
- **Parent phase (unmodified):** `FKC-033` final commit `a2822daa03894077be6eb3b048cf7089e2205b6a` (`fkc033/results/run.zip` SHA-256 `03e7be3655551d71afe9345382af69170bae8922c510f411cd4f90a246dbf7b4`)
- **Prospective registration commit:** `c8e4f6ec428e218608fcfccaa7106e5cb16f83dd` (locked before implementation)
- **Frozen code commit:** `9b06f2cb45dacc36e9a9a651c44c97c80d50dfe9` (`code_or_registry_dirty: false`)
- **Compute / Foundation:** Pure `{S, K}` combinatory logic, normal-order demand-driven `βη` reduction, CPU only, `0` GPU, `0` gradient. Total wall time `480.9205s` (`panels=0.5409s`, `E1=205.9059s`, `E2=223.6987s`, `E3=50.5541s`).
- **Environment:** `Windows-11-10.0.26300-SP0`, Python `3.13.2`, NumPy `2.5.3`, UTC `2026-12-08T12:31:17.032343+00:00`.
- **Archive hashes (`fkc034/results/SHA256SUMS`):**
  - `be36b0185ff55458b9865c377f4629c56b668f56bf22f84dfb3d4ffbdeb195d0  run.zip` (`167,544` bytes; `e1.json` `1,167,002` B, `e2.json` `952,345` B, `e3.json` `46,668` B)
  - `c7212ff09fb98a4c36412816efc999710866bfaf91f80df7d4d66d670218ebb0  summary.json` (`7,814` bytes)
- **Non-retroactive freeze:** All ten frozen verdicts below, frozen code `9b06f2c`, and all five P2 disclosures / ten P3 notes are preserved verbatim without modification. Prior phases `FKC-001` through `FKC-033` were not modified (`git diff --stat a2822da 9b06f2c` touches only 12 files under `fkc034/`).

---

## 1. Frozen Confirmatory Verdicts (`6 SUPPORTED / 4 NOT_SUPPORTED / 0 UNINFORMATIVE`)

| ID | Hypothesis | Frozen Verdict | Decisive Evidence (per seed) | Key Disclosure / Threshold Note |
|---|---|---|---|---|
| `H1a` | `transitive_integrity_and_artifact_elimination` | **NOT_SUPPORTED** | Integrity `25/25`, dangling `0`, leaked `0`, runtime hits `0`; median `lambda_depth` reduction `1.0` (`RANDOM`, `FIFO`); `DL_COMPACT` `ld_abs = [15, 16, 15, 11, 15]` | Fails pre-registered `<= 15` on 1 seed (`33113`: `16` vs `15`). All structural integrity checks pass; residual rate `1.5–2.0 / 10k` matches uncompiled `LITERAL_DL_COMPACT` (`0.4–1.6 / 10k`) (P2-5). |
| `H1b` | `sensitivity_order_and_memory_stability` | **SUPPORTED** | `DL - LAZY u_hard = [21, 20, 19, 17, 19]`; peak memory savings `[0.7970, 0.7983, 0.8076, 0.7968, 0.8254]`; `DL - RANDOM = [37, 29, 28, 26, 27]`; `DL - FIFO = [39, 33, 32, 34, 37]` | Compiled tombstones charged (`2 + raw_nodes`). Even charging unfreed bank headers (`+2`/evicted entry) preserves `0.677–0.708` savings (P3-8). |
| `H2a` | `sound_derived_and_extensional_law_discovery` | **SUPPORTED** | Soundness failures `0`, ground-sub mismatches `0 / 36,624`; `n_active_derived_min = [123, 120, 147, 124, 119]`; `n_ext_active_derived_min = [62, 65, 67, 56, 65]` | Automated check reuses `eval_demand` and first 64 canonical IDs; blind reviewer independently re-proved `120/120` archived catalog laws using a fresh de Bruijn `λβη` normalizer (P2-2). |
| `H2b` | `structured_discovery_beats_shuffled_and_primitive` | **NOT_SUPPORTED** | `DL active = [123..147]` vs `SHUFFLED = [1, 1, 0, 1, 1]`; `DL beyond_SK7 = [22, 13, 18, 16, 13]` vs `PRIM_BFS = 0` (`PRIM_BFS active = 232`) | Fails pre-registered `zero_ctrl_ok_if_treat_gte: 15` on 2 seeds (`34127`, `34147`: `13 < 15`). `PRIM_BFS` (`n=1`) certifies more shallow weak laws (`232`, `215` weak, `17` extensional) using `87,343` allocs (P2-4). |
| `H2c` | `falsification_driven_revision_recovers_laws` | **SUPPORTED** | `rev_proved = [501, 433, 440, 425, 438]`; `rev_precision = [0.2155, 0.1936, 0.1901, 0.1920, 0.1884]`; `rev_proved_active = [161, 125, 160, 144, 127]` | All 5 seeds exceed `>= 80`, `>= 0.10`, and `>= 15`. |
| `H2d` | `meta_consolidation_compresses_theory` | **NOT_SUPPORTED** | `meta2_proved_derived = [10, 9, 10, 10, 9]`; `meta2_subsumed = [115, 76, 80, 68, 75]`; `compression_ratio = [1.5745, 1.5529, 1.5177, 1.5459, 1.5343]` | Passes `meta2` (`>= 3`) and subsumption (`>= 25`), but fails `compression_ratio >= 1.80` on all 5 seeds (`W1` starts at `2.5532` and decays toward `1.5745` by `W6` as late specific laws accumulate). |
| `H2e` | `compact_organization_expands_law_breadth` | **SUPPORTED** | `active_diffs = [51, 43, 67, 46, 52]`, `active_ratios = [1.7083, 1.5584, 1.8375, 1.5897, 1.7761]`; `beyond_SK7` `DL = [22, 13, 18, 16, 13]` vs `LAZY = [0, 0, 0, 0, 0]` | **Critical disclosure (P2-1):** passes `beyond_SK7` ratio only under an unregistered `ctrl=0 & treat>0` rule (`Infinity` in `summary.json`). Under `H2b`'s `>= 15` clause, `H2e` would be `NOT_SUPPORTED`; if `x/0` is undefined, all seeds fail. |
| `H3a` | `prospective_unseen_collision_explanation` | **SUPPORTED** | `false_positives = [0, 0, 0, 0, 0]`; `full - prim frac = [0.0798, 0.1038, 0.0767, 0.0731, 0.0737]`; `full - prim = [1456, 2070, 1281, 1276, 1280]`; `full - (prim+const) = [680, 904, 620, 653, 638]` | Exceeds thresholds (`+0.03`, `+200`, `+50`), but strict `d×d` gain is only `0.3–0.7%` (`11–32` pairs), so the `7–10%` gain is concentrated on pairs containing `K`/`S` (P2-3). |
| `H3b` | `law_guided_derivation_simplification` | **SUPPORTED** | `semantic_mismatches = [0, 0, 0, 0, 0]`; `extra_strictly_simplified = [1480, 2097, 1286, 1304, 1311]` (`8,049–13,053` extra `prim_leaves` saved) | Denominator is `unseen_dups` only, so `H3b` largely re-counts `H3a` plus `5–28` partial reductions per seed (P2-3). |
| `H3c` | `online_law_shortcut_total_cost_payback` | **NOT_SUPPORTED** | `wrong_skips = [0, 0, 0, 0, 0]`; `charged - direct u_hard_adm = [-2, -2, -3, -4, -2]` (median `-2.0`); diagnostic `amortized - direct = [2, 0, 0, 0, 0]` | Honest short-horizon payback negative: `~190.7k` W1–W4 theory allocs reduce W5–W6 exec budget more than skipping `5,455–10,351` duplicate pairs saves. |

**Independent Proof DAG Replays (`fkc034.verify`):**
- `E1 BOUNDED_DL_COMPACT` seed `33107`: `ok=True`, `149` nodes, `54` targets, `3,516` verification allocs.
- `E1 UNBOUNDED_LAZY_EXEC` seed `33107`: `ok=True`, `110` nodes, `33` targets, `3,098` verification allocs.
- `E2 BOUNDED_DL_COMPACT` seed `34123`: `ok=True`, `148` nodes, `3,574` verification allocs.

---

## 2. Study E1 — `FKC-033 P2-3` Structural Integrity & Paired Sensitivity (`seeds = [33107, 33113, 33119, 33149, 33151]`, `1.8M` exec allocs)

The unified 3-state executable dependency tracker (`MODE_DEAD=0`, `MODE_UNCOMP=1`, `MODE_COMP=2`) in `fkc034/sk_learner.py` eliminates all dangling compiled `("D", v)` references after eviction across all 25 bounded compiled runs (`25/25` window-end transitive BFS checks `ok`, `0` dangling references, `0` leaked dead rules, `0` runtime dangling hits).

### 2.1 Paired Comparison Against Frozen `FKC-033` (`a2822da`)

| Arm | `FKC-033` `lambda_depth` | `FKC-034` `lambda_depth` | `Δ ld_abs` | `FKC-033` `u_hard` | `FKC-034` `u_hard` | `Δ u_hard` | `Δ peak_eff_nodes` | Peak Comp Tombstones (raw nodes) |
|---|---|---|---|---|---|---|---|---|
| `BOUNDED_DL_COMPACT` | `[134, 117, 180, 33, 81]` | `[15, 16, 15, 11, 15]` | `[-119, -101, -165, -22, -66]` | `[55, 52, 51, 50, 51]` | `[54, 52, 51, 50, 51]` | `[-1, 0, 0, 0, 0]` | `[0, +22, +22, 0, +13]` | `[3, 2, 3, 3, 4]` (`[27, 24, 27, 35, 36]`) |
| `BOUNDED_DUAL_TIER` | `[172, 249, 250, 163, 120]` | `[17, 16, 13, 16, 24]` | `[-155, -233, -237, -147, -96]` | `[59, 66, 55, 58, 62]` | `[59, 64, 55, 58, 62]` | `[0, -2, 0, 0, 0]` | `[0, +13, +122, 0, +15]` | `[2, 2, 3, 3, 3]` (`[18, 18, 27, 27, 27]`) |
| `BOUNDED_BACKBONE_TENURED` | `[1, 1, 1, 1, 2]` | `[1, 1, 1, 1, 2]` | `[0, 0, 0, 0, 0]` | `[27, 28, 26, 28, 30]` | `[27, 28, 26, 28, 30]` | `[0, 0, 0, 0, 0]` | `[0, 0, 0, 0, 0]` | `[0, 0, 0, 0, 0]` (`[0..0]`) |
| `BOUNDED_FIFO_RECENT` | `[791, 249, 305, 817, 235]` | `[0, 1, 0, 0, 0]` | `[-791, -248, -305, -817, -235]` | `[17, 19, 19, 21, 16]` | `[15, 19, 19, 16, 14]` | `[-2, 0, 0, -5, -2]` | `[-121, -298, +248, +1725, +348]` | `[82, 28, 31, 82, 28]` (`[702, 184, 203, 702, 184]`) |
| `BOUNDED_RANDOM_EVICT` | `[1942, 2097, 1936, 1708, 871]` | `[1, 0, 0, 0, 0]` | `[-1941, -2097, -1936, -1708, -871]` | `[20, 27, 23, 29, 21]` | `[17, 23, 23, 24, 24]` | `[-3, -4, 0, -5, +3]` | `[+1610, -1385, -3843, -594, -668]` | `[48, 42, 45, 52, 47]` (`[397, 362, 377, 494, 407]`) |
| `BOUNDED_STATIC_SMALL` | `[2, 2, 2, 2, 1]` | `[2, 2, 2, 2, 1]` | `[0, 0, 0, 0, 0]` | `[7, 6, 10, 7, 5]` | `[7, 6, 10, 7, 5]` | `[0, 0, 0, 0, 0]` | `[0, 0, 0, 0, 0]` | `[0, 0, 0, 0, 0]` (`[0..0]`) |
| `UNBOUNDED_LAZY_EXEC` | `[1, 1, 1, 0, 1]` | `[1, 1, 1, 0, 1]` | `[0, 0, 0, 0, 0]` | `[33, 32, 32, 33, 32]` | `[33, 32, 32, 33, 32]` | `[0, 0, 0, 0, 0]` | `[0, 0, 0, 0, 0]` | `[0, 0, 0, 0, 0]` (`[0..0]`) |
| `LITERAL_DL_COMPACT` | `[6, 4, 8, 2, 8]` | `[6, 4, 8, 2, 8]` | `[0, 0, 0, 0, 0]` | `[46, 44, 44, 44, 44]` | `[46, 44, 44, 44, 44]` | `[0, 0, 0, 0, 0]` | `[0, 0, 0, 0, 0]` | `[0, 0, 0, 0, 0]` (`[0..0]`) |

All four arms that had zero compiled evictions (`BACKBONE_TENURED`, `STATIC_SMALL`, `UNBOUNDED_LAZY_EXEC`, `LITERAL_DL_COMPACT`) are **bit-exact** matches to frozen `FKC-033`. All `FKC-033` qualitative rankings hold (`DUAL_TIER` med `59` > `DL_COMPACT` `51` > `LITERAL_DL` `44` > `UNBOUNDED_LAZY` `32` > `BACKBONE` `28` > `RANDOM` `23` > `FIFO` `16` > `STATIC_SMALL` `7`). Notably, repairing dangling rules slightly lowered `RANDOM` (`-3..-5` on 3 seeds, `+3` on 1) and `FIFO` (`-2..-5` on 3 seeds) because aborted dangling evaluations previously terminated cheap before consuming normal reduction budgets.

### 2.2 Repaired E1 Additional Medians & Diagnostic Strict `d×d` Sensitivity (`300k` allocs, `0` `K`/`S` leaks, `0` dangling)

| Arm | Med `u_core` / `u_ext` / `u5_dl12` | Med `peak_eff_nodes` | Med `attempts` / `admitted` | Med `evict` / `reconst` | Strict `d×d` `new_bsk7` (med) | Strict `d×d` `bsk7/att` (med) |
|---|---|---|---|---|---|---|
| `BOUNDED_DL_COMPACT` | `69` / `76` / `55` | `21,977` | `77,330` / `8,570` | `6,568` / `201` | `[68, 56, 51, 50, 48]` (`51`) | `0.00845` |
| `BOUNDED_DUAL_TIER` | `77` / `84` / `64` | `18,722` | `77,324` / `21,690` | `19,688` / `5,039` | `[22, 25, 30, 48, 43]` (`30`) | `0.00745` |
| `LITERAL_DL_COMPACT` | `64` / `69` / `54` | `4,450` | `50,730` / `7,529` | `5,527` / `141` | `[24, 25, 19, 30, 25]` (`25`) | `0.00763` |
| `BOUNDED_STATIC_SMALL` | `31` / `32` / `21` | `37,610` | `36,027` / `2,002` | `0` / `0` | `[1, 6, 4, 6, 11]` (`6`) | `0.00589` |
| `UNBOUNDED_LAZY_EXEC` | `56` / `57` / `36` | `110,537` | `35,799` / `14,581` | `0` / `0` | `[2, 1, 0, 0, 1]` (`1`) | `0.00108` |

---

## 3. Study E2 — Autonomous Equational Law Development (`seeds = [34123, 34127, 34129, 34141, 34147]`, `1.8M` exec + `6×60k=360k` theory cap)

All learners and `TheoryBuilder` receive only pure `{K, S}` ground collision events (zero target identities, zero `CLASSIC_20` labels, zero panel flags). Every arm recorded `0` soundness failures and `0` ground-substitution mismatches (`36,624` total ground-substitution checks across all arms and seeds).

### 3.1 Final Consolidated Theory (`W6`) Across Arms

| Arm | `uniq_dups` (range) | `theory_allocs` | `total_cert` | `|T_min|` | `const_min` | `active_min` (`weak` / `ext` / `undec`) | `beyond_SK7` (`ext`) | `rev_proved` (`active`) | `meta2` (`subsumed`) | `comp_ratio` | `chain_proved` | Concepts |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `BOUNDED_DL_COMPACT` | `50,816–53,266` | `285.8k–286.0k` | `[740, 660, 727, 623, 649]` | `[470, 425, 479, 403, 423]` | `[346, 304, 331, 278, 303]` | `[123, 120, 147, 124, 119]` (`54–80` / `56–67` / `0`) | `[22, 13, 18, 16, 13]` (`[16, 9, 13, 12, 9]`) | `[501, 433, 440, 425, 438]` (`125–161`) | `[10, 9, 10, 10, 9]` (`68–115`) | `1.5177–1.5745` | `154–185` | `5–10` |
| `LITERAL_DL_COMPACT` | `29,876–34,299` | `285.9k–286.0k` | `[586, 542, 614, 668, 575]` | `[354, 323, 368, 440, 330]` | `[244, 230, 259, 253, 235]` | `[109, 92, 108, 186, 94]` (`36–127` / `54–59` / `0`) | `[0, 0, 8, 10, 0]` (`[0, 0, 7, 8, 0]`) | `[401, 363, 382, 472, 365]` (`93–240`) | `[14, 9, 9, 12, 9]` (`81–99`) | `1.5182–1.7424` | `123–182` | `6–8` |
| `UNBOUNDED_LAZY_EXEC` | `20,373–23,108` | `286.0k–286.3k` | `[542, 495, 542, 443, 565]` | `[306, 314, 327, 237, 311]` | `[233, 236, 246, 158, 243]` | `[72, 77, 80, 78, 67]` (`23–43` / `35–55` / `0`) | `[0, 0, 0, 0, 0]` (`[0..0]`) | `[314, 274, 306, 294, 325]` (`77–110`) | `[11, 9, 9, 11, 9]` (`90–109`) | `1.5764–1.8692` | `71–154` | `6–7` |
| `LITERAL_PRIMSIZE` | `16,889–22,105` | `282.0k–286.1k` | `[578, 464, 506, 464, 563]` | `[335, 280, 289, 301, 314]` | `[249, 218, 226, 217, 242]` | `[85, 61, 62, 83, 71]` (`23–45` / `38–47` / `0`) | `[0, 0, 0, 0, 0]` (`[0..0]`) | `[332, 249, 264, 295, 324]` (`71–108`) | `[11, 8, 8, 10, 9]` (`72–108`) | `1.5415–1.7930` | `110–192` | `6–8` |
| `SHUFFLED_CONJ_CONTROL` | `50,816–53,266` | `285.6k–285.8k` | `[20, 9, 12, 9, 12]` | `[11, 6, 9, 5, 8]` | `[9, 4, 8, 3, 6]` | `[1, 1, 0, 1, 1]` (`0` / `0–1` / `0`) | `[0, 0, 0, 0, 0]` (`[0..0]`) | `[6, 1, 0, 1, 1]` (`0–2`) | `[0..0]` (`0`) | `1.3333–1.8182` | `0` | `0` |
| `PRIM_BFS` (`n=1`) | `6,967` | `87,343` | `360` | `288` | `55` | `232` (`215` / `17` / `0`) | `0` (`0`) | `95` (`36`) | `5` (`36`) | `1.2500` | `47` | `4` |

Note: every arm includes `n_prim_min = 1` primitive rule (`K x y -> x` discovered autonomously from collisions; `S` is 3-var and not matched by 1–2 var templates). Theory wall time: `DL_COMPACT` `6.47–6.74s`, `LITERAL_DL` `4.67–4.90s`, `UNBOUNDED_LAZY` `2.69–3.67s`, `LITERAL_PRIMSIZE` `2.64–3.62s`, `SHUFFLED` `6.32–7.02s`, `PRIM_BFS` `4.52s`. `weak_undecided = 0` on all active derived laws across all arms (`weak_nf` terminated cleanly on every side).

### 3.2 `BOUNDED_DL_COMPACT` Seed `34123` Incremental Trajectory (`W1–W6`)

| Win | New Dups | `theory_allocs_cum` | `dir_proved` | `rev_proved` | `meta2` (`sub`) | `back_sub` | `chain_proved` | `|T_min|` | `active_min` | `beyond_SK7` | `total_cert` | `comp_ratio` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `W1` | `7,246` | `47,683` | `79` | `156` | `5` (`62`) | `146` | `14` | `94` | `30` | `0` | `240` | `2.5532` |
| `W2` | `9,833` | `95,366` | `59` | `107` | `1` (`8`) | `45` | `40` | `216` | `72` | `1` | `407` | `1.8843` |
| `W3` | `10,616` | `143,053` | `17` | `72` | `2` (`15`) | `33` | `46` | `274` | `84` | `0` | `498` | `1.8175` |
| `W4` | `7,054` | `190,656` | `16` | `27` | `0` (`0`) | `5` | `30` | `312` | `101` | `1` | `541` | `1.7340` |
| `W5` | `11,043` | `238,320` | `47` | `75` | `2` (`30`) | `38` | `52` | `398` | `107` | `18` | `665` | `1.6709` |
| `W6` | `7,192` | `285,954` | `11` | `64` | `0` (`0`) | `3` | `3` | `470` | `123` | `22` | `740` | `1.5745` |

Final `W6` breakdown for seed `34123`: arity distribution `1-var: 459, 2-var: 11`; source distribution `direct: 150, revised: 310, meta2_lhead: 10`. Top autonomous behavioral concept templates (grouping distinct combinators satisfying the same schema): `(?H (c0 v0)) = (c0 v0)` (`58` members), `(?H (c0 (c0 v0))) = (c0 v0)` (`32`), `(?H (c0 v0)) = v0` (`18`), `(?H (c10 v0)) = v0` (`6`), `(?H (c0 v0)) = (c1 v0)` (`5`).

### 3.3 Independently Verified Law Examples (`BOUNDED_DL_COMPACT`, seed `34123`)

All 60 archived `DL_COMPACT` laws (plus 60 `UNBOUNDED_LAZY_EXEC` laws = `120/120`) were re-proved both by `fkc034.verify` and by the blind reviewer's independent de Bruijn `λβη` normalizer and `weak_nf` routine (`*` marks constants outside `RawSK_{<=7}`):

- `((e24[a=2] x0) (K x1)) -> x1` (`W1`, `meta2_lhead`, `2-var`, `weak`)
- `((e5[a=3] x0) (e10[a=3] x1)) -> x1` (`W1`, `meta2_lhead`, `2-var`, `extensional_eta`)
- `((e5[a=3] x0) (e31[a=3] x1)) -> (e24[a=2] x1)` (`W1`, `meta2_lhead`, `2-var`, `extensional_eta`)
- `((e5[a=3] x0) (K (K x1))) -> (K x1)` (`W1`, `meta2_lhead`, `2-var`, `extensional_eta`)
- `((e35[a=4] x0) (K x1)) -> (S x1)` (`W3`, `meta2_lhead`, `2-var`, `weak`)
- `((e2654*[a=3] x0) (K x1)) -> (K x1)` (`W5`, `meta2_lhead`, `2-var`, `extensional_eta`, `beyond_SK7=True`)
- `((S K) x0) -> e6/I[a=1]` (`W1`, `direct`, `1-var`, `const`, `extensional_eta`)
- `((S e1361*[a=6]) x0) -> e3631*[a=5]` (`W5`, `direct`, `1-var`, `const`, `extensional_eta`, `beyond_SK7=True`)
- Sample falsification-driven revision (`W1`): refuted `((e18 x0) = x0)` → witness-unfolded head `K` (`0`) → proved `((e18 (K x0)) = (K x0))`.
- Sample deductive law-to-law chain: `(((e301[a=3] e3/KI[a=2]) x0) (K x1)) -> x1` (`2-var`).

---

## 4. Study E3 — Prospective Generalization, Simplification & Online Payback (Frozen `W1–W4` Theory → `W5–W6`)

### 4.1 E3a Own-Stream Unseen `W5–W6` Explanation & E3b Simplification (`0` FP, `0` semantic mismatches everywhere)

| Arm | `unseen_dups` | `PRIM_REWRITE` frac | `PRIM+CONST` frac | `DIRECT_ONLY` frac | `FULL_THEORY` frac | `full - prim` | `full - (prim+const)` | `E3b extra_simp` (`leaves saved`) |
|---|---|---|---|---|---|---|---|---|
| `BOUNDED_DL_COMPACT` | `16,698–19,941` | `0.5012–0.5291` | `0.5437–0.5756` | `0.5928–0.6320` | `0.5810–0.6210` | `[1456, 2070, 1281, 1276, 1280]` | `[680, 904, 620, 653, 638]` | `[1480, 2097, 1286, 1304, 1311]` (`8,049–13,053`) |
| `LITERAL_DL_COMPACT` | `8,327–11,201` | `0.4740–0.5836` | `0.5409–0.6372` | `0.5854–0.6966` | `0.5691–0.6831` | `[945, 376, 1118, 1162, 1178]` | `[436, 181, 447, 486, 495]` | `[960, 394, 1134, 1179, 1197]` (`2,132–7,227`) |
| `UNBOUNDED_LAZY_EXEC` | `2,223–6,533` | `0.3577–0.5521` | `0.3577–0.6897` | `0.3794–0.7386` | `0.3794–0.7373` | `[62, 1213, 1198, 52, 55]` | `[62, 331, 308, 52, 55]` | `[62, 1213, 1198, 52, 55]` (`151–6,333`) |
| `LITERAL_PRIMSIZE` | `2,479–5,501` | `0.2848–0.4125` | `0.3465–0.4659` | `0.2901–0.4488` | `0.3497–0.4659` | `[279, 27, 8, 294, 279]` | `[0, 8, 8, 0, 0]` | `[279, 27, 8, 294, 279]` (`24–1,763`) |
| `PRIM_BFS` (`n=1`) | `4,175` | `0.5337` | `0.5487` | `0.5447` | `0.5509` | `72` (`+0.0172`) | `9` | `60` (`333`) |

Observation: `DIRECT_ONLY` slightly outperforms `FULL_THEORY` (`T_min`) on `BOUNDED_DL_COMPACT` (`+0.0019` to `+0.0118`) and `LITERAL_DL_COMPACT` (`+0.0133` to `+0.0196`). Backward subsumption reduces rule count, but replacing a 1-step specific law with a multi-step chain can exhaust the `max_steps=6` rewrite cutoff (see P3-10).

### 4.2 E3a Diagnostic Generalization: Strict `d×d` Probe & Shared Cross-Arm Corpus

- **Strict derived × derived probe (`300k` allocs, `0` `K`/`S` pairs, `0` FP):**
  - `BOUNDED_DL_COMPACT`: `unseen_dups = [3900, 4436, 4293, 4341, 4309]`, `prim_frac = 0.3282–0.5010`, `full_frac = 0.3328–0.5085`, `full - prim = [18, 11, 32, 30, 18]` (`+0.3–0.7%`), `beyond_const = [11, 7, 22, 18, 7]`.
  - `UNBOUNDED_LAZY_EXEC`: `unseen_dups = [345, 323, 321, 282, 337]`, `prim_frac = 0.2137–0.2725`, `full_frac = 0.2137–0.2783`, `full - prim = [2, 1, 3, 0, 0]`, `beyond_const = [0, 1, 1, 0, 0]`.
- **Shared canonical key-indexed `W5–W6` collision corpus (`total = [33501, 36392, 34811, 35146, 33166]`):**
  - `BOUNDED_DL_COMPACT`: covered `31,374–34,391`, `full_explained = 19,520–23,085` (`full - prim = [2684, 3664, 3708, 2687, 2741]`, `0.5827–0.6403` of total, `0.6204–0.6713` of covered).
  - `LITERAL_DL_COMPACT`: covered `28,502–32,282`, `full - prim = [2400, 3503, 3465, 2603, 2481]` (`0.5204–0.6071` of total).
  - `UNBOUNDED_LAZY_EXEC`: covered `24,275–27,505`, `full - prim = [1476, 2226, 2091, 1513, 1573]` (`0.4245–0.4752` of total).
  - `LITERAL_PRIMSIZE`: covered `24,161–27,433`, `full - prim = [1391, 2189, 2065, 1410, 1462]` (`0.4027–0.4697` of total).
  - `PRIM_BFS`: covered `17,483–21,402`, `full - prim = [620, 660, 631, 638, 615]` (`0.3363–0.4157` of total; `0.6467–0.7424` of covered shallow subset).

### 4.3 E3c Online Law-Shortcut Continuation (`W5–W6`, `0` wrong skips across all seeds/modes)

| Seed | `W1–W4 theory_allocs` | Direct `u_hard` (`att`, `wall`) | Charged `u_hard` (`att`, `skips`, `tot_alloc`, `wall`) | Amortized `u_hard` (`att`, `skips`, `wall`) | `chg - dir` | `amo - dir` |
|---|---|---|---|---|---|---|
| `34123` | `190,656` | `53` (`78,102`, `1.491s`) | `51` (`73,655`, `8,671`, `1,799,421`, `1.519s`) | `55` (`80,942`, `11,567`, `1.992s`) | `-2` | `+2` |
| `34127` | `190,741` | `52` (`76,103`, `1.579s`) | `50` (`71,381`, `10,351`, `1,798,805`, `2.204s`) | `52` (`78,508`, `13,225`, `2.152s`) | `-2` | `0` |
| `34129` | `190,737` | `52` (`75,327`, `1.462s`) | `49` (`66,298`, `5,455`, `1,798,803`, `1.061s`) | `52` (`77,101`, `10,509`, `1.743s`) | `-3` | `0` |
| `34141` | `190,591` | `53` (`79,158`, `1.421s`) | `49` (`71,757`, `7,257`, `1,799,166`, `1.228s`) | `53` (`81,303`, `11,067`, `1.934s`) | `-4` | `0` |
| `34147` | `190,744` | `51` (`75,808`, `1.280s`) | `49` (`71,673`, `8,678`, `1,798,811`, `1.498s`) | `51` (`78,340`, `11,273`, `1.912s`) | `-2` | `0` |

Note: `wall` in `Charged` and `Amortized` includes uncharged verification re-evaluations checking `wrong_skips == 0` (P3-6).

---

## 5. Provenance & Non-Independence Disclosures

- **Provenance:** Pure `{K, S}`, binary application, `eval_demand`, `weak_nf`, anti-unification/revision/meta2/chaining operators = `HUMAN_SPECIFIED_PRIOR`. Ground collision trajectories, certified laws, revised laws, `meta2` generalizations, deduced chains, and behavioral concept classes = `PROTOMIND_CORE_GENERATED` (synthesized inside a fixed mechanism, without modifying the learner's own rule). `U_core` (`267`), `U_ext` (`375`), `U_hard` (`350`), `U5_a3` (`2,459`), `U5_a4` (`5,639`), `U5_a4_dl_ge12` (`5,210`), `RawSK_{<=7}` (`1,261`), structural flags, and `CLASSIC_20_KEYS` = `EVALUATOR_ONLY`.
- **Non-independence:** `H1a`/`H1b` share the 5 paired `E1` runs reusing `FKC-033` seeds. `H2a`–`H2e` and `H3a`–`H3c` share the same 5 `BOUNDED_DL_COMPACT` trajectories (`[34123..34147]`).
- **Full review disclosures:** Five material `P2` disclosures and ten `P3` notes are recorded verbatim in `fkc034/REVIEW_RECORD.md`. Key interpretive caveat: **`H2e` depends on an unregistered `ctrl=0 & treat>0` rule** (P2-1), **`H3a`/`H3b` gains occur mainly on pairs involving `K`/`S` rather than strict `d×d`** (P2-3), and **`PRIM_BFS` beats `DL_COMPACT` on shallow weak law count** (`232` vs `119–147`) while failing on `beyond_SK7` (`0` vs `13–22`) and `extensional_eta` (`17` vs `56–67`) (P2-4).
