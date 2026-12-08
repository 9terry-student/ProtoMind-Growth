# FKC-029 results

FKC-029 verified that the 3-element Murskiĭ groupoid `T3_000001022` structurally suppresses single-term compositional reuse (`H1a`, `H1b`, `H1c` **SUPPORTED**), and evaluated pure `{S, K}` combinatory logic as a single domain-free alternative executable foundation. On the preregistered confirmatory `COMPILED_MDL` arm, all five developmental hypotheses were **NOT_SUPPORTED** (`H2`, `H3`, `H4`, `H5a`, `H5b`). At the same time, the deterministic `COMPILED_PRIMSIZE` control (and post-hoc exploratory `D2` pairing with `LITERAL_PRIMSIZE`) showed that `{S, K}` does supply nontrivial compositional reach (`u_hard = 27` at 1.5M allocs and `32` at 1.75M vs `PRIM_BFS` `6`, `8`, and `13` even at 3.0M allocs), exposing a scheduling failure in greedy behavioral MDL rather than a flat ceiling in the foundation.

## E1. Structural reassessment of `T3_000001022` vs `NAND`

All three foundation-diagnosis theorems passed independent adversarial review with zero counterexamples for all arities `n >= 1`:

1. **Theorem 1 (exact rooted-graph congruence):** canonicalizing any looped head to `head = -1` and pruning edges incident to self-looped vertices yields a 1-to-1 congruence with all reachable term operations of `T3_000001022`.
2. **Theorem 2 (zero single-term DAG reuse gap):** first-visit DAG unfolding preserves both truth table and exact reachable gate count, so `min_dag_size(f) == min_tree_size(f)` for every operation `f` and every `n >= 1`.
3. **Theorem 3 (polynomial tree-size ceiling):** `max min_tree_size(n) == max(2n - 1, C(n, 2)) <= C(n, 2) + n` for every `n >= 1`.

| Rank `n` | Distinct ops / canonical graphs | Mismatches | Max min tree size | `C(n,2)+n` | Sum of min trees | Shared corpus DAG gates | Corpus sharing ratio | Elapsed (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 11 | 0 | 3 | 3 | 15 | 9 | 1.6667 | 0.78 |
| 3 | 64 | 0 | 5 | 6 | 152 | 61 | 2.4918 | 15.42 |
| 4 | 523 | 0 | 7 | 10 | 1,861 | 519 | 3.5857 | 1,126.60 |
| 5 | 7,706 | 0 | 10 | 15 | 39,949 | 7,701 | 5.1875 | 12,666.15 |

Notes on E1 boundary checks and calibration:

- **Cross-term sharing boundary:** Theorem 2 forbids internal reuse inside a *single* term (`min_dag == min_tree`), not shared subexpressions across the multi-term corpus (ratios `1.67x` to `5.19x` above).
- **Circuit depth vs tree size:** depth distributions at ranks 2–4 are `{0:2, 1:4, 2:5}`, `{0:3, 1:9, 2:39, 3:13}`, and `{0:4, 1:16, 2:150, 3:353}`.
- **Direct DAG verification:** exhaustive check at rank 2 (all 11 ops, `max_gates = 3`) found `0` strict DAG gaps. Across 1,500 sampled DAGs per rank (ranks 2–5), `1,353 / 1,319 / 1,260 / 1,235` contained internal reuse (naive unfolded trees up to `93 / 62 / 47 / 71` gates), with `0` semantic mismatches and `0` gate-count discrepancies.
- **Rank-5 count check:** `algebra_diag.py` verifies `7,706` canonical graphs against the closed-form count without running direct BFS closure at rank 5; independent blind review confirmed `2, 11, 64, 523, 7,706, 242,149` for `n = 1..6` via an independent closed-form derivation.
- **NAND calibration:** at rank 2 (16 functions), `XOR2` has `min_tree_size = 5` and `witness_dag_size = 4` (`gap = 1`). At rank 3, `255` of `256` functions occur through tree size 13: `XNOR3` has `min_tree_size = 13`, `witness_dag_size = 9` (`gap = 4`), and `XOR3` has `min_tree_size >= 14`, `witness_dag_size = 8` (`gap >= 6`).
- **Carrier recovery:** the full `T3_000001022` carrier rule (`f(a,b) = 0` iff `a=0`, `b=0`, or `a=b=1`, else `a`) was verified in **9 table reads** (`0.0105 ms`). Non-finite equational axiomatizability therefore coexists with a 1-line semantic law and zero single-term DAG leverage.

## E2. Pure `{S, K}` combinatory logic (confirmatory, 1.5M allocs)

The unbiased evaluation universe (never exposed to any learner) contains all eta-normal relevant proper combinators: `U_core = 267` (arity ≤3, leaves ≤4), `U_ext = 375` (arity ≤4, leaves ≤4), `U5_a3 = 2,459` (leaves 5, arity ≤3), and `U5_a4 = 5,639` (leaves 5, arity ≤4). Exhaustive raw `{S, K}` enumeration through leaf count 7 (`20,134` trees total, `16,896` at leaf 7, `311,511` allocs, `81` abstains) yielded `1,262` distinct canonical behaviors (`24` in `U_core`, `25` in `U_ext`), leaving **`U_hard = 350`**. Independent review confirmed none of the 81 abstained trees hides a `U_ext` behavior.

Each arm received 6 windows × `250,000` = `1,500,000` AST node allocations (seeds `[29101, 29119, 29143, 29167, 29191]` for stochastic/tie-broken arms; exact final totals `1,500,001–1,503,880`).

| Arm | Seeds | `U_hard` (med / values) | `U_ext` | `U5_a3` / `U5_a4` | `proper > SK7` | Distinct total | Abstain rate | Wall (s) | Library bytes |
| --- | ---: | --- | ---: | --- | --- | --- | --- | --- | --- |
| `PRIM_BFS` | 1 | **6** | 31 | 26 / 34 | 378 | 3,812 | 0.0063 | 1.8975 | — |
| `PRIM_SAMPLE` | 5 | **9** `[9,6,8,10,11]` | 28–33 | 21–23 / 25–27 | 102–126 | 2,237–2,307 | 0.0043–0.0050 | 1.6161–1.6541 | — |
| `LITERAL_UNIFORM` | 1 | **12** | 33 | 29 / 32 | 211 | 4,836 | 0.0810 | 1.3594 | 38,511 |
| `COMPILED_UNIFORM` | 1 | **12** | 33 | 29 / 32 | 224 | 5,841 | 0.0853 | 1.8728 | 537,501 |
| `COMPILED_PRIMSIZE` | 1 | **27** | 52 | 39 / 49 | 617 | 9,454 | 0.0245 | 3.1915 | 649,285 |
| `LITERAL_MDL` | 5 | **6** `[6,6,6,6,6]` | 15 | 1–2 / 2–3 | 143–147 | 1,294–1,314 | 0.0665–0.0681 | 1.4753–1.5320 | 10,927–11,103 |
| `COMPILED_MDL` | 5 | **6** `[6,6,6,6,6]` | 15 | 10–11 / 11–12 | 209–219 | 2,082–2,108 | 0.0737–0.0739 | 2.6776–2.7157 | 49,221–50,119 |
| `COMPILED_RANDOM` | 5 | **0** `[0,0,2,0,0]` | 1–6 | 0–2 / 0–2 | 0–19 | 82–587 | 0.0775–0.9389 | 0.6825–5.8317 | 5,437–114,116 |
| `COMPILED_MDL_RESET` | 5 | **4** `[4,4,4,4,4]` | 11 | — | — | 603–613 | — | 3.2856–3.3605 | — |

**Preregistered verdicts (frozen, unmodified):**

| Hypothesis | Verdict | Decisive evidence |
| --- | --- | --- |
| `H1a_exact_graph_bijection` | **SUPPORTED** | `[11, 64, 523, 7706]`, 0 truth-table mismatches across ranks 2–5. |
| `H1b_zero_single_term_dag_gap` | **SUPPORTED** | Theorem 2 + 0/6,000 unfolding mismatches + 0 rank-2 gaps; NAND `XOR2` gap `1`, `XOR3` gap `>= 6`. |
| `H1c_polynomial_ceiling_and_cheap_recovery` | **SUPPORTED** | Max tree sizes `[3, 5, 7, 10]` match `max(2n-1, C(n,2)) <= C(n,2)+n`; 9 reads, `0.0105 ms`. |
| `H2_primitive_gap` | **NOT_SUPPORTED** | `COMPILED_MDL` median `6` vs `PRIM_BFS` `6`, `max(PRIM_SAMPLE)` `11`. |
| `H3_consolidation_over_uniform_and_random` | **NOT_SUPPORTED** | `COMPILED_MDL` median `6` vs `LITERAL_UNIFORM` `12`, `COMPILED_UNIFORM` `12`, `COMPILED_PRIMSIZE` `27`, `COMPILED_RANDOM` median `0`. |
| `H4_compilation_causal_effect` | **NOT_SUPPORTED** | `COMPILED_MDL` `6` vs `LITERAL_MDL` `6`; paired alloc wins `0/5`, wall-rate wins `0/5` (`2.68–2.72 s` vs `1.48–1.53 s`). |
| `H5a_cross_window_compounding` | **NOT_SUPPORTED** | Paired reset wins `5/5` (`6` vs `4`), but primary longest cross-window ancestry chain = **`1`** (`< 3`). Alternative reading counting distinct cross-window DAG ancestry edges = **`3`** on all 5 seeds (`h5a_alternative_dag_edge_reading = SUPPORTED`; reported without relaxing the primary verdict). |
| `H5b_asymmetry` | **NOT_SUPPORTED** | Proof DAG verification passes (`99 / 1,500,000 = 7e-5 < 0.10`), but cold `PRIM_BFS` at 1.5M recovers **`2/6` (`0.3333 >= 0.25`)**. |

**Verified structural observation on `COMPILED_MDL` (stepping-stone hypothesis):** measured behavioral description lengths (`dl = arity + nf_size`) are `I = 2`, `K = 3`, `B = S (K S) K = 8`, `S = 10`, `K S = 11`, and `S (K S) = 13`. Reaching `B` (`dl = 8`) from `{S, K}` passes through `S` + `K S` (pair priority `dl(S) + dl(K S) = 21`). Our working hypothesis — not yet isolated by a dedicated ablation beyond the contrast with `COMPILED_PRIMSIZE` — is that greedy `dl(i) + dl(j)` scheduling traps the budget inside low-`dl` pairs and starves higher-`dl` intermediate building blocks.

## D1. Reconstruction, downstream transfer, aliasing, and evaluator-only inventory

- **D1a (1.75M extension window, non-frozen — see Deviations):** `PRIM_BFS` `u_hard = 8` (`U5_a4 = 34`, `p>7 = 380`), `LITERAL_UNIFORM` `12` (`32`, `218`), `COMPILED_UNIFORM` `13` (`32`, `231`), `COMPILED_PRIMSIZE` `32` (`64`, `944`), `LITERAL_MDL[0]` `6` (`3`, `147`), `COMPILED_MDL[0]` `6` (`14`, `233`).
- **D1b (`COMPILED_MDL` seed 29101, 6 `U_hard` discoveries):** exported proof DAG has `16` nodes (`14` proper combinators independently checked unfolded from `{K, S}`), replaying in `30` steps and `99` allocs (`7e-5` of the 1.5M discovery budget). Matched 1.5M `PRIM_BFS` recovered `2/6` (`0.3333`). Evaluating those 6 hits took `46` allocs / `14` steps (`0.170–0.196 ms`) compiled vs `327` allocs / `95` steps (`0.309–0.325 ms`, `0` timeouts at 40k) unfolded raw (`7.11x` alloc speedup; compiled includes `+1` pair alloc per entry while raw does not, slightly understating the ratio).
- **D1c (ground-probe aliasing):** reported `0` false collisions across 73 proper combinators on probe banks of size 4, 8, and 16. **This result is uninformative** (see Deviation 8 below) and does not establish absence of finite-probe aliasing.
- **D1d (evaluator-only classic inventory, 20 combinators):** `COMPILED_MDL` (seed 29101) found `7/20` (`I, K, KI/c0, M, W, S, O`); `PRIM_BFS` found `11/20`.

## D2. Post-hoc exploratory diagnostic (does not alter frozen verdicts)

Recorded in `results/d2_exploratory.json` via `python -m fkc029.d2_exploratory` to inspect `COMPILED_PRIMSIZE` against an unfolded `LITERAL_PRIMSIZE` twin and a wall-matched 3.0M `PRIM_BFS`:

| Exploratory arm | Budget (allocs) | `U_hard` | `U5_a3` / `U5_a4` | `proper > SK7` | Attempts | Distinct total | Wall (s) |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `LITERAL_PRIMSIZE` | 1,500,323 | 24 | 37 / 47 | 599 | 27,620 | 8,603 | 2.3521 |
| `COMPILED_PRIMSIZE` | 1,500,031 | 27 | 39 / 49 | 617 | 32,006 | 9,454 | 3.2073 |
| `LITERAL_PRIMSIZE` (ext) | 1,750,959 | 24 | 37 / 47 | 606 | 29,474 | 8,720 | 2.6071 |
| `COMPILED_PRIMSIZE` (ext) | 1,750,004 | 32 | 52 / 64 | 944 | 37,835 | 14,065 | 4.0228 |
| `PRIM_BFS` (wall-matched) | 3,000,004 | 13 | 29 / 37 | 630 | 154,306 | 5,661 | 3.7812 |

At 1.5M allocs, `COMPILED_PRIMSIZE`'s 27 `U_hard` discoveries have an `87`-node proof DAG verified in `196` steps / `925` allocs (`0.00062` of 1.5M), with `6/27` (`0.2222`) recovered by cold 1.5M `PRIM_BFS` and `2.82x` alloc speedup (`288` compiled vs `811` unfolded raw; `0.473–0.485 ms` vs `0.572–0.740 ms`). Its evaluator-only classic inventory hit `12/20` (`I, K, KI/c0, M, T, W, B, S, c2, Q, R, O`) and missed `8/20` (`C, V, c3, c4, B1, F, L, U`). Because `D2` is post-hoc, these numbers motivate a future preregistered study rather than claiming confirmatory support.

## Registered protocol deviations and audit boundaries

Prospective JSON registrations in `registry/` were left unmodified; all deviations surfaced by independent blind review are documented explicitly:

1. **Unlisted DAG-blowup guards:** `max_visits = 4 * max_allocs` and `_check_tree_bound` were added to `sk_core.py` after the first run hung for 54 minutes on shared exponential DAGs (`_check_tree_bound` counts a `D` reference as 1 node).
2. **Canonicalization depth asymmetry:** `max_canon_depth = 4` counts a `D` reference as 1 level while an unfolded term spends multiple levels. Reviewer probes showed 23/136 and 9/77 `LITERAL`-only abstains cleared at depth 12. This favors `COMPILED`, yet `H4` stayed `NOT_SUPPORTED`.
3. **Git commit timing:** `registry/*.json` files were authored before executing E2, but remain untracked pending explicit user authorization to commit; code edits adding blowup guards and fixing review P1s occurred after the initial registration files.
4. **`H5a` metric ambiguity:** `E2_SK_DEVELOPMENT.json` specified `>= 3 cross-window DAG ancestry edges` without distinguishing longest-path chain length (`1`, frozen primary `NOT_SUPPORTED`) from distinct cross-window edges in the ancestry DAG (`3`, reported as `h5a_alternative_dag_edge_reading = SUPPORTED`).
5. **E1 `H1b` exhaustive rank scope:** registration mentions exhaustive DAG checks at ranks 2–4; code ran exhaustive check at rank 2 (all 11 ops) plus 1,500 sampled DAG unfolding checks per rank at ranks 2–5, with Theorem 2 proved algebraically for all `n >= 1`.
6. **D1a extension window:** continued admitting newly discovered entries instead of freezing the Window-6 library, and covered 6 arms.
7. **D1b self-compositions:** the registered self-composition execution timing sub-check was omitted.
8. **D1c ground-probe check:** used probe banks `4/8/16` (vs `8/16/32`) and `RawSK_{<=5}` (vs `<=6`, excluding `U_hard`), and hashed the normal form after a single argument, leaving 72/73 combinators stuck rather than producing ground I/O.
9. **`COMPILED_RANDOM` key range:** sampled uniform bucket keys in `2..40` vs observed MDL range `2..51` (no verdict impact; `COMPILED_PRIMSIZE` at `27` is the strongest `H3` control).
10. **Verifier scope:** `verify.py` verifies `SHA256SUMS`, zip structure, H1a–c formulas and verdicts, proof DAG replay from `{K, S}`, `U_ext` membership of `U_hard` keys, budget bounds, and `summary.json` verdicts/panel sizes/carrier reads; it does not cross-check non-verdict `summary.json` metric blocks, recompute `h5a_alternative_dag_edge_reading`, re-check absence of `U_hard` keys from `RawSK_{<=7}` (separately confirmed 0/12 by reviewer), or recompute rank 4–5 graph counts directly.

[Takeover audit](TAKEOVER_AUDIT.md) · [Registered protocols](registry/) · [Execution state](EXECUTION_STATE.md) · [Independent readout](results/summary.json) · [Reproduction and handoff](RESUME_HANDOFF.md)
