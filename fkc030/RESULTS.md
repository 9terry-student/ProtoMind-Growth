# FKC-030 results

FKC-030 conducted preregistered investigations of cumulative construction, knowledge compilation, and evaluation-criterion limits in pure `{S, K}` combinatory logic on branch `research/protomind-fkc-030-cumulative-construction`, descended from verified FKC-029 commit `83526404961c323d2d2f69732fd017a4f8a4db50`. All earlier phases (`FKC-001` through `FKC-029`) and frozen FKC-029 verdicts remain unmodified. Prospective registrations (`E1_COMPILATION_AND_REUSE.json`, `E2_EVALUATION_AND_SCHEDULING.json`, `E3_CUMULATIVE_AND_DIAGNOSTICS.json`, `REGISTRATION_SHA256SUMS`) were committed before execution at `aa441e4c08d3b8c369186c6952dd96a40328240d`.

Across the **12 preregistered confirmatory hypotheses**, **5 are SUPPORTED** (`H1`, `H2a`, `H3b_primsize`, `H3c`, `H5`) and **7 are NOT_SUPPORTED** (`H2b`, `H2c`, `H3a`, `H3b_dagsize`, `H4a`, `H4b`, `H6`). The central empirical picture separates four effects that were confounded in earlier phases:

1. **Deduplicated congruence reuse dominates primitive search** (`H1` **SUPPORTED**): unfolded `LITERAL_PRIMSIZE` reaches `U_hard = 33` on all 5 seeds vs `PRIM_BFS` `13` (`2.54x`, `+20`) and `max(PRIM_SAMPLE)` `12` (`2.75x`, `+21`).
2. **Macro compilation helps on execution allocations, not on wall-clock time or storage-charged allocations** (`H2a` **SUPPORTED**, `H2b` **NOT_SUPPORTED**, `H2c` **NOT_SUPPORTED**): `COMPILED_PRIMSIZE` reaches median `39` (`+6` paired gain, `5/5` wins vs `LITERAL_PRIMSIZE` `33`) at `2.4M` `exec_allocs`, driven entirely by macro execution (`COMPILED_EXEC_ONLY_PRIMSIZE` matches `39` with identical `[38, 43, 41, 39, 38]` values at `34%` of the stored nodes). However, under interleaved `2.0 s` wall-clock matching, `LITERAL_PRIMSIZE` beats or ties `COMPILED_PRIMSIZE` on all 5 seeds (`23` vs `21`, `0/5` wins for compiled), and when rule-table `retention_nodes` are charged against the `2.4M` budget, `COMPILED_PRIMSIZE_CHARGED` drops to `31` (`< 33`).
3. **Behavioral output-DL fails primarily due to the metric, not greedy starvation alone** (`H3a` **NOT_SUPPORTED**, `H3b_primsize` **SUPPORTED**, `H3c` **SUPPORTED**, `H3b_dagsize` **NOT_SUPPORTED**): 1:1 round-robin interleaving on `OUT_DL` collapses `U_hard` from median `16` to `1` (`abstain_rate` jumps `0.0691 -> 0.3961`), while uncompressed syntactic length (`COMPILED_PRIMSIZE`, `39`) beats `OUT_DL_GREEDY` (`16`), `OUT_DL_INTERLEAVED` (`1`), `COMPILED_UNIFORM` (`16`), `COMPILED_DAGSIZE` (`4`), and `COMPILED_RANDOM` (`0`). Every `U_hard` hit in `COMPILED_PRIMSIZE` seed `30103` (`38/38 = 100%`) crosses a strict non-monotonic `OUT_DL` barrier, and `OUT_DL_GREEDY` spends `87.17%` of attempts on duplicates (vs `61.03%` for `COMPILED_PRIMSIZE`).
4. **Reset control and frozen transfer pass, but deep cross-window compounding and recovery asymmetry do not** (`H4a`, `H4b`, `H6` **NOT_SUPPORTED**; `H5` **SUPPORTED**): retaining the library strictly beats periodic resets `5/5` on both `PRIMSIZE` (`39` vs `23`) and `DAGSIZE` (`4` vs `0`), yet `max(cw_chain_depth)` among `U_hard` stays at `1` (`< 3`) on all 5 seeds. Proof DAG replay verification is `0.05%` of discovery allocations (`1,194 / 2,400,000`), but cold `2.4M` `PRIM_BFS` already recovers `13/38` (`34.21% >= 25%`).

## Unbiased evaluation universe and `RawSK_{<=7}` catalog

No evaluator universe or target combinator is exposed to any learner. Under the registered FKC-030 limits (`max_steps = 400`, `max_allocs = 1,200`, `max_visits = 4,800`, `max_arity = 6`, `max_lambda_depth = 12`, `max_canon_tree = 1,200`):

- Exact eta-normal relevant proper combinator panels: `U_core = 267` (arity `<= 3`, leaves `<= 4`), `U_ext = 375` (arity `<= 4`, leaves `<= 4`), `U5_a3 = 2,459` (leaves `5`, arity `<= 3`), `U5_a4 = 5,639` (leaves `5`, arity `<= 4`).
- Exhaustive `RawSK_{<=7}` enumeration (`20,134` trees, `16,896` at leaf `7`, `108,154` steps, `310,690` allocs): **`1,261` distinct canonical behaviors** (`24` in `U_core`, `25` in `U_ext`), leaving **`U_hard = 350`**.
- `RawSK_{<=7}` had **`82` abstains** (`allocs: 5`, `arity: 68`, `steps: 1`, `visits: 8`), vs `1,262` distinct / `81` abstains in FKC-029 due to the updated FKC-030 `max_lambda_depth` / `max_canon_tree` limits. Independent blind review verified that **0 of the 82 abstains hide a `U_ext` member** (`9` non-normalizing, `73` outside `U_ext`).

## Summary of preregistered confirmatory verdicts (12 total, frozen)

| Hypothesis | Verdict | Decisive evidence |
| --- | --- | --- |
| `H1_congruence_over_primitives` | **SUPPORTED** | `LITERAL_PRIMSIZE` med `33` vs `PRIM_BFS` `13` (`2.54x`, `+20`) and `max(PRIM_SAMPLE)` `12` (`2.75x`, `+21`); threshold `>= 2.0x` and `>= +10`. |
| `H2a_compilation_primsize_alloc` | **SUPPORTED** | `COMPILED_PRIMSIZE` `[38,43,41,39,38]` (med `39`) vs `LITERAL_PRIMSIZE` `[33,33,33,33,33]` (med `33`); paired gains `[+5,+10,+8,+6,+5]`, `5/5` wins, med gain `+6` (`>= +3`). |
| `H2b_compilation_primsize_wall` | **NOT_SUPPORTED** | Interleaved `2.0 s` wall budget: `COMPILED_PRIMSIZE` `[21,25,23,21,20]` (med `21`) vs `LITERAL_PRIMSIZE` `[22,27,23,23,21]` (med `23`); paired diffs `[-1,-2,0,-2,-1]`, `0/5` wins (both beat `PRIM_BFS` med `2`). |
| `H2c_compilation_dagsize_alloc` | **NOT_SUPPORTED** | `COMPILED_DAGSIZE` `[4,4,5,4,4]` (med `4`) vs `LITERAL_DAGSIZE` `[2,2,2,2,2]` (med `2`); `5/5` wins but paired gains `[+2,+2,+3,+2,+2]`, med gain **`+2`** (`< +3`). |
| `H3a_greedy_starvation_effect` | **NOT_SUPPORTED** | `OUT_DL_INTERLEAVED` `[1,2,1,1,1]` (med `1`) vs `OUT_DL_GREEDY` `[16,16,7,16,7]` (med `16`); paired diffs `[-15,-14,-6,-15,-6]`, `0/5` wins. |
| `H3b_primsize_over_output_dl_and_controls` | **SUPPORTED** | `COMPILED_PRIMSIZE` med `39` beats `OUT_DL_GREEDY` `16` (`2.44x`, `+23`), `OUT_DL_INTERLEAVED` `1` (`39.0x`, `+38`), `COMPILED_UNIFORM` `16` (`2.44x`, `+23`), `COMPILED_RANDOM` `0` (`+39`); threshold `>= 1.5x` and `>= +8`. |
| `H3b_dagsize_over_output_dl_and_controls` | **NOT_SUPPORTED** | `COMPILED_DAGSIZE` med `4` fails against `OUT_DL_GREEDY` `16` and `COMPILED_UNIFORM` `16`. |
| `H3c_stepping_stone_and_duplicate_sink` | **SUPPORTED** | `COMPILED_PRIMSIZE` seed `30103` strict `OUT_DL` barrier rate **`38/38` (`100.0% >= 50%`)**; med duplicate rate `OUT_DL_GREEDY` `0.8717` vs `COMPILED_PRIMSIZE` `0.6103` (`+0.2614 >= +0.10`). |
| `H4a_cross_window_compounding_primsize` | **NOT_SUPPORTED** | Beats `COMPILED_PRIMSIZE_RESET` `[23,25,24,22,22]` `5/5` (gains `[+15,+18,+17,+17,+16]`), **but** `max(cw_chain_depth)` on `U_hard` = **`1`** on all 5 seeds (`0/5 >= 3`). |
| `H4b_cross_window_compounding_dagsize` | **NOT_SUPPORTED** | Beats `COMPILED_DAGSIZE_RESET` `[0,1,2,0,0]` `5/5` (gains `[+4,+3,+3,+4,+4]`), **but** `max(cw_chain_depth)` on `U_hard` = **`1`** on all 5 seeds (`0/5 >= 3`). |
| `H5_frozen_downstream_transfer` | **SUPPORTED** | Frozen `+400k` transfer: `COMPILED_PRIMSIZE` union `U_hard` med `40` (`[38,43,41,40,39]`) vs `PRIM_BFS` 2.8M `13` (`3.08x >= 1.5x`), union `U5_a4` med `76` (`[72,79,76,76,77]`) vs `37` (`2.05x >= 1.25x`), new `U_hard`/`U5_a4` in **`5/5` seeds**. |
| `H6_discovery_verification_asymmetry` | **NOT_SUPPORTED** | Proof DAG (`114` nodes) replays in `1,194` allocs (`0.000498 < 0.05`), **but** cold `2.4M` `PRIM_BFS` recovers **`13/38` (`0.3421 >= 0.25`)**. |

## E1 & E2. Main allocation-matched arms (`6 x 400,000 = 2,400,000 exec_allocs`)

Paired seeds for all 5-seed arms: `[30103, 30113, 30133, 30161, 30181]`. Values show median (min–max) for 5-seed arms; `prim_steps = 0` on all compiled arms because primitives `K` (`D_0`) and `S` (`D_1`) are invoked through the compiled rule table and counted under `macro_steps`.

| Arm | Study | Seeds | `U_hard` (med / values) | `U_ext` | `U5_a3` / `U5_a4` | `proper > SK7` | `rel >= 6` | Distinct | Attempts | Dup rate | Abstain rate | Wall (s) | Retention nodes | Library bytes |
| --- | --- | ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `PRIM_BFS` | E1 | 1 | **13** | 38 | 29 / 37 | 401 | 262 | 4,374 | 125,092 | 0.9597 | 0.0053 | 3.59 | 0 | 0 |
| `PRIM_SAMPLE` | E1 | 5 | **11** `[12,11,10,11,11]` | 33 (32–35) | 26 / 32 | 167 | 160 | 3,219 | 75,052 | 0.9509 | 0.0063 | 3.24 | 0 | 0 |
| `LITERAL_PRIMSIZE` | E1 | 5 | **33** `[33,33,33,33,33]` | 58 | 53 / 65 | 1,310 | 644 | 15,707 | 40,231 | 0.5878 | 0.0216 | 5.63 | 31,410 | 135,011 |
| `COMPILED_EXEC_ONLY_PRIMSIZE` | E1 | 5 | **39** `[38,43,41,39,38]` | 64 (63–68) | 60 / 72 | 1,550 | 715 | 20,556 | 56,133 | 0.6107 | 0.0231 | 8.68 | 439,112 | 1,399,669 |
| `COMPILED_PRIMSIZE` | E1/E2 | 5 | **39** `[38,43,41,39,38]` | 64 (63–68) | 60 / 72 | 1,549 | 715 | 20,498 | 55,897 | 0.6103 | 0.0230 | 8.34 | 1,300,812 | 3,472,979 |
| `COMPILED_PRIMSIZE_CHARGED` | E1 | 5 | **31** `[31,31,31,31,31]` | 56 | 48 / 60 | 963 | 498 | 12,753 | 36,450 | 0.6278 | 0.0225 | 5.42 | 804,123 | 2,142,083 |
| `LITERAL_DAGSIZE` | E1 | 5 | **2** `[2,2,2,2,2]` | 26 | 18 / 24 | 72 | 135 | 6,134 | 11,297 | 0.3612 | 0.0960 | 4.60 | 12,264 | 51,188 |
| `COMPILED_DAGSIZE` | E1/E2 | 5 | **4** `[4,4,5,4,4]` | 29 (29–30) | 20 / 26 | 100 | 156 | 7,633 | 15,134 | 0.4095 | 0.0863 | 6.52 | 1,200,241 | 3,168,730 |
| `OUT_DL_GREEDY` | E2 | 5 | **16** `[16,16,7,16,7]` | 31 (17–31) | 16 / 17 | 388 | 9 | 4,883 | 83,283 | 0.8717 | 0.0691 | 6.36 | 71,438 | 242,791 |
| `OUT_DL_INTERLEAVED` | E2 | 5 | **1** `[1,2,1,1,1]` | 6 (5–8) | 2 / 3 | 29 | 2 | 442 | 5,176 | 0.5203 | 0.3961 | 2.16 | 109,099 | 301,000 |
| `COMPILED_UNIFORM` | E2 | 1 | **16** | 38 | 35 / 39 | 275 | 208 | 6,928 | 15,730 | 0.4432 | 0.1165 | 3.55 | 560,610 | 1,580,094 |
| `LITERAL_UNIFORM` | E2 | 1 | **14** | 36 | 30 / 34 | 241 | 185 | 6,286 | 13,994 | 0.4509 | 0.1000 | 2.69 | 12,568 | 51,619 |
| `COMPILED_RANDOM` | E2 | 5 | **0** `[0,0,0,0,0]` | 3 (1–4) | 1 / 1 | 0 (0–1) | 1 | 131 | 2,407 | 0.0230 | 0.8766 | 2.69 | 34,907 | 92,630 |

Key mechanistic findings in E1/E2:

- **Execution-only vs full compilation:** `COMPILED_EXEC_ONLY_PRIMSIZE` produces the exact same `U_hard` counts `[38, 43, 41, 39, 38]` as `COMPILED_PRIMSIZE` (`attempts` med `56,133` vs `55,897`) without storing `canon_rules`, cutting `retention_nodes` from `1,300,812` to `439,112` (`-66%`) and serialized library bytes from `3.47 MB` to `1.40 MB`. Thus the `H2a` allocation gain comes from macro execution alone (`357,058` / `349,916` macro steps vs `585,128` primitive steps in `LITERAL_PRIMSIZE`).
- **Storage-charged sensitivity (`COMPILED_PRIMSIZE_CHARGED`):** charging `retention_nodes` directly against `2.4M` leaves median `1,596,121` `exec_allocs` (`804,123` `retention_nodes`), reducing `U_hard` to `31` across all 5 seeds — **below** unfolded `LITERAL_PRIMSIZE` (`33`, which uses only `31,410` `retention_nodes`).
- **Why `COMPILED_DAGSIZE` underperforms (`4` vs `39`):** scheduling by compressed DAG vertex count admits deeply reused, rapidly growing trees early (`abstain_rate = 0.0863`, `allocs` abstains `806` on seed `30103`, only `15,134` attempts at `2.4M` allocs vs `55,897` for `PRIMSIZE`), inflating rule bodies (`3.17 MB` across `7,633` entries vs `3.47 MB` across `20,498` entries in `PRIMSIZE`).
- **Why `OUT_DL_INTERLEAVED` collapses (`1` vs `16`):** cyclic round-robin over all active `dl(i) + dl(j)` sums (`[2, 65]` in `OUT_DL_GREEDY` seed `30103`) spends half of all turns on very high-`dl` pairs that immediately exhaust per-call `max_allocs = 1,200` (`1,519` alloc abstains on seed `30103`, `abstain_rate = 0.3961`, collapsing total attempts from `83,283` to `5,176`).
- **Stepping-stone barrier profiles (seed `30103`):**
  - `COMPILED_PRIMSIZE` (`38` `U_hard`): `38/38` (`100%`) have a strict `OUT_DL` barrier, `37/38` (`97.37%`) have an ancestor with `dl > dl(S) = 10`; barrier hump min/med/max = `2 / 5.0 / 74`, peak pair `dl` min/med/max = `18 / 22.0 / 85`.
  - `OUT_DL_GREEDY` (`16` `U_hard`): `15/16` (`93.75%`) have a barrier, `12/16` (`75.0%`) exceed `dl = 10`, with peak pair `dl` capped at `13 / 16.0 / 16`.
  - `COMPILED_UNIFORM` (`16` `U_hard`): `16/16` (`100%`), peak pair `dl` `20 / 22.0 / 34`. `COMPILED_DAGSIZE` (`4` `U_hard`): `4/4` (`100%`), hump med `26.0`, peak pair `dl` med `39.5`.

## E1b. Interleaved wall-clock matched comparison (`2.0 s` `perf_counter`, cyclic rotation)

| Arm | `U_hard` values (5 seeds) | `U_hard` med | `U5_a4` values | Attempts med | `exec_allocs` med | `cpu_sec` med |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| `PRIM_BFS` | `[3, 1, 2, 1, 2]` | **2** | `[32, 31, 31, 31, 32]` | 64,448 | 1,128,306 | 2.000 |
| `LITERAL_PRIMSIZE` | `[22, 27, 23, 23, 21]` | **23** | `[43, 47, 43, 46, 41]` | 18,560 | 827,206 | 2.000 |
| `COMPILED_PRIMSIZE` | `[21, 25, 23, 21, 20]` | **21** | `[43, 46, 42, 43, 41]` | 17,728 | 508,279 | 2.000 |
| `LITERAL_DAGSIZE` | `[2, 2, 2, 2, 2]` | **2** | `[13, 17, 17, 21, 18]` | 6,016 | 1,128,507 | 2.016 |
| `COMPILED_DAGSIZE` | `[2, 2, 2, 2, 2]` | **2** | `[13, 16, 17, 17, 17]` | 5,696 | 800,058 | 2.016 |

In Python, `COMPILED_PRIMSIZE`'s rule-substitution and table-maintenance overhead consumes fewer AST allocations per second (`508k` vs `827k` `exec_allocs` in `2.0 s`), leaving `COMPILED_PRIMSIZE` behind `LITERAL_PRIMSIZE` (`17,728` vs `18,560` attempts; `0/5` wins on `U_hard`).

## E3. Reset controls and frozen Window-7 transfer (`+400,000 exec_allocs`)

- **Reset controls (`6 x 400k` reset to `{K, S}`, exact union credited):**
  - `COMPILED_PRIMSIZE_RESET`: `U_hard = [23, 25, 24, 22, 22]` (med `23`, `U5_a4 = [48,48,45,47,44]`, distinct `6,567–7,040`, wall `9.81–10.16 s`) vs non-reset `[38, 43, 41, 39, 38]` (med `39`, `5/5` wins).
  - `COMPILED_DAGSIZE_RESET`: `U_hard = [0, 1, 2, 0, 0]` (med `0`, `U5_a4 = [12,12,13,12,12]`, distinct `2,079–2,395`, wall `6.90–7.38 s`) vs non-reset `[4, 4, 5, 4, 4]` (med `4`, `5/5` wins).
  - Cross-window depth failure (`H4a`/`H4b`): `max(cw_chain_depth)` on `U_hard` is `1` (`cw_dag_edges = 2`) for both `COMPILED_PRIMSIZE` and `COMPILED_DAGSIZE` across all 5 seeds (`LITERAL_PRIMSIZE` reaches `[2, 1, 2, 2, 2]`; `OUT_DL_GREEDY` reaches `[2, 2, 1, 2, 1]` with `cw_dag_edges` `[6, 6, 4, 6, 4]`).
- **Frozen Window-7 transfer (`admit_new = False`, `+400k` exec allocs, total `2.8M`):**
  - Cold `PRIM_BFS` at `2.8M` (`2,800,006` allocs, `144,824` attempts, max leaf `9`, `4.15 s`): `U_hard = 13`, `U5_a4 = 37`, `distinct = 5,184`.
  - `COMPILED_PRIMSIZE`: new `U_hard = [0, 0, 0, 1, 1]`, new `U5_a4 = [4, 6, 4, 8, 3]`; union `U_hard = [38, 43, 41, 40, 39]` (med `40`), union `U5_a4 = [72, 79, 76, 76, 77]` (med `76`).
  - `COMPILED_EXEC_ONLY_PRIMSIZE`: new `U_hard = [0, 0, 0, 1, 1]`, new `U5_a4 = [3, 6, 4, 7, 3]`; union `U_hard = [38, 43, 41, 40, 39]`, union `U5_a4 = [72, 79, 76, 76, 77]`.
  - `LITERAL_PRIMSIZE`: new `U_hard = [3, 6, 6, 2, 4]`, new `U5_a4 = [1, 3, 4, 1, 4]`; union `U_hard = [36, 39, 39, 35, 37]` (med `37`), union `U5_a4 = [66, 68, 69, 66, 69]` (med `68`).
  - `COMPILED_DAGSIZE`: new `U_hard = [1, 1, 0, 1, 1]`, new `U5_a4 = [2, 2, 2, 2, 2]`; union `U_hard = [5, 5, 5, 5, 5]`, union `U5_a4 = [28, 28, 28, 28, 28]`.
  - `LITERAL_DAGSIZE`: new `U_hard = [2, 2, 2, 2, 2]`, new `U5_a4 = [3, 2, 0, 1, 2]`; union `U_hard = [4, 4, 4, 4, 4]`, union `U5_a4 = [26, 26, 25, 26, 26]`.
  - `OUT_DL_GREEDY`: new `U_hard = [1, 1, 1, 1, 1]`, new `U5_a4 = [2, 2, 3, 4, 3]`; union `U_hard = [17, 17, 8, 17, 8]`, union `U5_a4 = [19, 19, 17, 21, 17]`.
  - `COMPILED_UNIFORM` / `LITERAL_UNIFORM`: union `U_hard` `19` (`+3`) / `15` (`+1`), union `U5_a4` `46` (`+7`) / `35` (`+1`).

## Diagnostics (`D1`–`D6`, seed `30103` where single-seed)

- **D1 (abstain-reason ledger, seed `30103`):** `lambda_depth` cutoffs are negligible in all main arms (`0`–`1` in `PRIM_BFS`, `PRIM_SAMPLE`, `PRIMSIZE`, `DAGSIZE`, `UNIFORM`, `RANDOM`; `36` in `OUT_DL_GREEDY`). Dominant abstain causes are `arity` in `PRIM_BFS` (`510/664`) and `OUT_DL_GREEDY` (`4,174/5,814`), vs `allocs` in `DAGSIZE` (`868` literal / `806` compiled), `OUT_DL_INTERLEAVED` (`1,519`), `UNIFORM` (`1,087` / `1,287`), and `COMPILED_RANDOM` (`1,860`).
- **D2 (immediate cost vs Windows 4–6 descendant utility, Spearman $\rho$):** each scheduler's *own* scheduling key strongly correlates negatively with `desc_all` due to pairing exposure, while **all immediate costs correlate weakly with `desc_u_hard`** (`|rho| <= 0.136`):

| Arm (seed `30103`) | W1–3 / W4–6 entries | Irrelevant frac (all) | `dl` vs `all / u_hard / u5` | `prim_leaves` vs `all / u_hard` | `dag_size` vs `all / u_hard` |
| --- | --- | ---: | --- | --- | --- |
| `COMPILED_PRIMSIZE` | 10,646 / 9,612 | 0.3412 | `-0.1915 / -0.0876 / -0.0875` | `-0.7134 / -0.1016` | `-0.3442 / -0.0751` |
| `COMPILED_DAGSIZE` | 3,435 / 4,196 | 0.3123 | `+0.2877 / -0.0787 / -0.0721` | `+0.0679 / -0.0922` | `-0.8358 / -0.0890` |
| `OUT_DL_GREEDY` | 1,711 / 3,195 | **0.7114** | `-0.8801 / -0.0942 / -0.1247` | `-0.4972 / -0.1291` | `-0.6174 / -0.1357` |
| `OUT_DL_INTERLEAVED` | 382 / 203 | 0.3863 | `+0.0402 / — / -0.0358` | `-0.1714 / —` | `-0.1864 / —` |
| `COMPILED_UNIFORM` | 4,955 / 1,971 | 0.2414 | `-0.1567 / -0.0865 / -0.0821` | `-0.2685 / -0.1053` | `-0.2632 / -0.1049` |

  Note the extreme **`0.7114` variable-dropping (`irrelevant`) fraction** admitted by `OUT_DL_GREEDY` (over 2x higher than `PRIMSIZE` `0.3412` and nearly 3x `UNIFORM` `0.2414`), because dropping arguments yields small output `dl`.

- **D3 (arity-saturating ground-probe aliasing — see P2 Deviation 1 below):** on `RawSK_{<=6}` (`154` proper combinators) and `RawSK_{<=6} + U_hard(PS0)` (`192` proper combinators), raw archived signatures report `17 / 17 / 16 / 16` collisions at probe-bank sizes `4 / 8 / 16 / 32` (`stuck_cells = 4 / 8 / 16 / 32`, `timeout_cells` up to `471` / `593`). **Post-hoc stratification check (archive left unmodified):** because the archived signature omits combinator arity, **16 of the 16 collisions at banks 16 and 32 are cross-arity pairs involving variable-dropping combinators** (e.g. `(2, 0)` vs `(3, 0)`, `(1, [0, 0])` vs `(2, [0, 0])`). Restricting to **same-arity** pairs yields **`1` collision at banks 4 and 8, and `0` collisions at banks 16 and 32**.
- **D4 (execution scaling & self-application, seed `30103`, 5-rep median ms, symmetric `+1` outer pair alloc):**
  - `COMPILED_PRIMSIZE` (`38` `U_hard`, `114`-node proof DAG, `verify_steps = 256`, `verify_allocs = 1,194`, `PRIM_BFS` recovery `13/38 = 0.3421`):
    - Direct eval (`38/38` both ok): compiled `405` allocs / `95` steps (`0.942 ms`) vs unfolded raw `1,166` allocs / `392` steps (`1.024 ms`) → **`2.88x` alloc speedup, `4.13x` step speedup**.
    - Self-application `(e e)` (`27/38` both ok, `11` both fail; raw `11` failures break down as `allocs: 7, steps: 2, lambda_depth: 1, arity: 1`): compiled `438` allocs / `55` steps (`6.644 ms` incl. abstains) vs raw `2,436` allocs / `826` steps (`89.434 ms` incl. abstains) → **`5.56x` alloc speedup, `15.02x` step speedup**.
  - `COMPILED_DAGSIZE` (`4` `U_hard`, `20`-node proof DAG, `verify_steps = 58`, `verify_allocs = 327`, `PRIM_BFS` recovery `3/4 = 0.75`):
    - Direct eval (`4/4` both ok): `64` vs `167` allocs (`2.61x`), `15` vs `55` steps (`3.67x`), `0.122 ms` vs `0.127 ms`.
    - Self-application (`2/4` both ok): `18` vs `181` allocs (`10.06x`), `4` vs `56` steps (`14.00x`), `1.199 ms` vs `28.384 ms`.
- **D5 (ancestry independence & internal reuse, seed `30103`):**
  - `COMPILED_PRIMSIZE` (`38` `U_hard`): `1` `U_hard` parent (`1` edge), `1` connected component excl. `{K, S}`, mean pairwise Jaccard `0.1443`, internal reuse `> 1.0` on `12/38` (`31.58%`, max `1.3333`) for `U_hard` and `9,812/20,258` (`48.44%`, max `1.80`) across all non-primitives.
  - `COMPILED_DAGSIZE` (`4` `U_hard`): `0` `U_hard` parents, Jaccard `0.1967`, internal reuse `> 1.0` on `3/4` (`75.0%`) for `U_hard` and `6,547/7,631` (`85.79%`, max `3.00`) overall.
  - `OUT_DL_GREEDY` (`16` `U_hard`): `2` `U_hard` parents (`7` edges), Jaccard `0.4419`, `cw_chain_depth` dist `{0:4, 1:2, 2:10}` (`max cw_dag_edges = 6`, `3` distinct windows), internal reuse `> 1.0` on `16/16` (`100%`, median `2.1566`, max `2.50`) for `U_hard` and `4,773/4,906` (`97.29%`, max `4.17`) overall.
- **D6 (evaluator-only classic inventory, 20 combinators, never exposed to learners):** `COMPILED_PRIMSIZE` **`15/20`** (adds `C`, `B1`, `Q`, `R`, `U` beyond `RawSK_{<=7}`), `OUT_DL_GREEDY` **`13/20`** (only arm to discover Church numeral `c4`, also `B1`, `U`), `PRIM_BFS` `12/20` (`Q`, `R` at leaf `8`), `COMPILED_UNIFORM` `11/20` (`R`), `COMPILED_DAGSIZE` `10/20`, `OUT_DL_INTERLEAVED` `6/20`. None of the arms found `V`, `c3`, `F`, or `L`.

## Disclosed protocol deviations and review notes (P2; zero P1 defects)

Prospective registrations in `registry/` were left unmodified. Independent blind review (`review-fkc030`, **PASS**) found **0 P1 defects** and surfaced **5 P2 deviations** (none alters any verdict) plus minor implementation notes:

1. **D3 false-collision artifact & stuck `I`:** archived D3 signatures omit combinator arity, so all `16` collisions at banks `16` and `32` are cross-arity pairs with variable-dropping combinators (`0` same-arity collisions at banks `16`/`32`; `1` at banks `4`/`8`). Because probing applies the eta-reduced arity, the first leaf-3 raw form of `I` in `raw_proper` is `S (S K)` (needs 3 args to fire `S`), so 1-arg application leaves `I` as the sole stuck item (`1` per probe tuple).
2. **`max_lambda_depth` parity boundary:** the depth check counts a level for partial applications that later eta-reduce away. Across `7,500` real pairs × `6` cutoffs × `3` modes (`135,000` evaluations), `LITERAL` abstained on `lambda_depth` while compiled modes succeeded on `5 / 1 / 1` pairs at cutoffs `0 / 1 / 2`, and **`0` pairs at the registered cutoff `12`** (real runs logged only `0–1` `lambda_depth` abstains per main `PRIMSIZE`/`DAGSIZE` arm).
3. **Post-attempt budget overshoots:** loops stop on the first attempt crossing the threshold, overshooting slightly: single-learner arms up to `+1,151`; reset arms up to `+3,698` (sum across 6 windows); frozen transfer up to `+1,093`; and `COMPILED_PRIMSIZE_CHARGED` landed at `2,400,009–2,400,359` vs registered `<= 2,400,000`.
4. **Uncommitted code during execution:** `registry/` was committed before execution (`aa441e4`), while `sk_core.py`, `sk_learner.py`, `run.py`, `verify.py`, and `results/` remained untracked during the run and await commit authorization. Independent full-scale `--skip-wall` replay verified exact non-timing equivalence against the archived `run.zip`.
5. **Incomplete D2 correlation grid:** `D2` reports `7` of the `9` cost × utility pairs; `prim_leaves` vs `desc_u5` and `dag_size` vs `desc_u5` are omitted.
6. **Minor accounting and implementation notes:**
   - `prim_steps = 0` on all compiled arms because `K` and `S` are stored as `D_0`/`D_1` rules and counted in `macro_steps`.
   - `PRIMSIZE`/`DAGSIZE` scheduler keys are capped at `1,000` (unlisted; never binds — max sum touched `10`, max `dag_size` `11`).
   - Tie-break starting index samples over all `(ka, kb)` pairs of the minimum sum rather than active-only pairs.
   - `InterleavedBucketPairScheduler` stores the round-robin pointer as an integer index into an insertion-growing sum list.
   - `max_canon_tree` is checked before top-level `eta_contract`.
   - D4's `raw_timeout_40k` field counts all abstain reasons (for `COMPILED_PRIMSIZE` seed `30103`'s `11` self-application failures: `allocs: 7, steps: 2, lambda_depth: 1, arity: 1`); `run_d4` does not re-check key equality against exported `u_hard_keys` (independently verified `0` mismatches).
   - `verify.py` imports `sk_core`/`run` helpers and permits small post-attempt budget slack; true independence was provided by `review-fkc030`'s scratch reference normalizer `ref.py`. `--skip-wall` zero-fills `E1b` while still printing an `H2b` verdict. Abstain-reason labels depend slightly on representation (`COMPILED` logs `1–3` `tree_bound` per seed vs `0` in `LITERAL`), without affecting accept/reject outcomes.

[Registered protocols](registry/) · [Execution state](EXECUTION_STATE.md) · [Independent readout](results/summary.json) · [Reproduction and handoff](RESUME_HANDOFF.md)
