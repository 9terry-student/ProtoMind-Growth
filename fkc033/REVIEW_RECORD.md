# FKC-033 independent blind review record

- **Reviewer agent:** `fkc033-blind-review` (read-only blind `reviewer`, task `task_agent_mxel4tp7_4`, closed cleanly)
- **Completed:** `2026-12-08 20:11 KST`
- **Branch / registration commit / frozen code commit:** `research/protomind-fkc-033-knowledge-organization` / `488f95fc23955e1e4c5fe4d24926816c82135730` / `b18342d0f4ee4618f219d0196acc4a8ce0eeb60c` (`code_or_registry_dirty: false`)
- **Archive hashes verified:**
  - `03e7be3655551d71afe9345382af69170bae8922c510f411cd4f90a246dbf7b4  run.zip` (`122,791` bytes)
  - `0418b668ba480557c9660753a6265d1e9b026cb60e0db3c326dfdc6180046eb8  summary.json` (`20,649` bytes)
- **Overall verdict:** **PASS_WITH_DISCLOSURES (`0` P0, `0` P1, `7` P2 disclosures incl. 1 non-verdict-flipping code defect `P2-3`, `9` P3 minor notes)**
- **Independent spot-replay:** Reviewer re-executed seed `33107` of `BOUNDED_DL_COMPACT` from frozen code in a separate read-only process and reproduced `run.zip` verbatim (`79,334` attempts, `u_hard_adm = 55`, `lambda_depth = 134`, `E3b` probes `FULL = 47`, `EARLY = 39`).

## Independent verdict recomputation (`10/10` exact match vs `summary.json`)

Seed order: `[33107, 33113, 33119, 33149, 33151]`.

| H | Verdict | Per-seed numbers | Margin vs registered threshold |
| --- | --- | --- | --- |
| `H1a` | **SUPPORTED** | `DL_COMPACT` `u_hard_gen/adm` `[55,52,51,50,51]`, `u5_g` `[133,132,128,121,127]`, mem savings vs lazy `[79.7,79.9,80.8,79.7,82.6]%`. Lazy `u_hard` `[33,32,32,33,32]`, `u5_g` `[65,62,64,65,63]`. Static `u_hard_g/a` `[34,30,25,34,26]`/`[7,6,10,7,5]`, `u5_g` `[57,55,54,57,54]`. | Vs lazy: `+19` (`>=+10`), `2.02×` (`>=1.50×`), `79.9%` (`>=60%`). Vs static: `+22`/`+46` (`>=+10`), `2.35×` (`>=1.50×`). **See `P2-3`, `P2-4`, `P2-6`.** |
| `H1b` | **SUPPORTED** | `DL_COMPACT` at `EXEC` final attempts `[41075,40711,43132,41191,40567]`: `[46,42,44,43,43]` vs `EXEC` `[33,33,34,33,33]`. | `5/5`, diffs `[13,9,10,10,10]`, med `+10` (`>=+6`). **See `P2-3`, `P2-4`.** |
| `H1c` | **SUPPORTED** | `DL_COMPACT` vs `SCHED_DL` (`u_hard` `[6,6,6,6,6]`, `rel6` `[2,2,2,2,2]`) and `FIXED_DL11` (`[28,27,28,28,28]`, `[104,91,107,104,108]`). | Vs `SCHED_DL`: `+45`, `333.0×`. Vs `FIXED_DL11`: `+23`, `6.35×` (need `>=+10`, `>=3.0×`). **See `P2-5`.** |
| `H1d` | **SUPPORTED** | (i) 1.8M: `LIT_DL_COMPACT` `[46,44,44,44,44]` vs `LIT` `[29,29,29,29,29]`. (ii) 2.0 s wall: `LIT_DL_COMPACT` `[44,40,38,40,37]`, `DL_COMPACT` `[40,37,33,37,34]` vs `LIT` `[23,22,20,22,22]`. | (i) `+15` (`>=+8`). (ii) `LIT_DL_COMPACT` `+18` (`>=+6`), `DL_COMPACT` `+15` (`>=+6`). |
| `H2a` | **SUPPORTED** | High-`dl` (`>11`) evicted proper ancestor fraction in `u_hard_adm`: `[0.945,0.942,0.941,0.940,1.000]`. | `5/5`, min `0.940` (`>=0.35`). **See `P2-2`.** |
| `H2b` | **NOT_SUPPORTED** | `DUAL_TIER` `rel8_g` `[266,261,263,271,266]` vs `DL_COMPACT` `[322,317,313,318,328]`; `rel6_r` `[4,7,9,4,2]`; `u_hard_a` `[59,66,55,58,62]` vs lazy `[33,32,32,33,32]`. | `u_hard` passes (`+26`). `rel8_g` fails (`0/5`, med `−56`, need `>=+40`); `rel6_r` fails (med `4`, need `>=100`). |
| `H2c` | **SUPPORTED** | `R_COMPACT` drops `[0,0,−2,0,0]` vs `R_BLOAT` drops `[−5,−10,−4,−9,−8]`. | `5/5`, diffs `[5,10,2,9,8]`, med `+8` (`>=+5`). **See `P2-1`.** |
| `H3a` | **SUPPORTED** | `DL_COMPACT` `[50,56,51,51,48]` vs lazy `[2,1,0,0,1]` and static `[1,5,4,6,11]`. | Vs lazy: `+50`, `56.0×` (`2` zero-hit → `inf`). Vs static: `+46`, `11.2×`. **See `P2-3`, `P2-4`, `P2-6`.** |
| `H3b` | **SUPPORTED** | `bsk7 / att`: `DL_COMPACT` `[0.00714,0.00960,0.00813,0.00802,0.00831]` vs lazy `[0.00210,0.00129,0,0,0.00108]`. | `5/5`, med ratio `7.72×` (`>=1.50×`). **See `P2-6`.** |
| `H3c` | **NOT_SUPPORTED** | Util `[0.569,0.598,0.439,0.615,0.455]` (gate passed). `FULL` `[47,53,46,44,51]` vs `EARLY` `[39,75,68,58,55]`. | `1/5` wins, med ratio `0.759×`, med diff `−14`. |

## Disclosed P2 findings (`7`, ordered most severe first)

1. **P2-1 — `H2c`'s direction is the reverse of its title.** `run.py:229-234` implements the registered rule verbatim, yet `R_COMPACT` subtree bans gave `u_hard` drops `[0, 0, −2, 0, 0]` (never lowered `U_hard`) while `R_BLOAT` bans gave `[−5, −10, −4, −9, −8]` (*raised* `U_hard` from `33` to `38–43`). Matched `DISJOINT_HIST_CTRL` bans hurt more than both subtree bans (`R_COMPACT` ctrl `[3,3,2,−10,3]`, `R_BLOAT` ctrl `[4,−4,4,−2,5]`). `R_COMPACT` attempt-matched drop is `None` in `5/5` seeds (`36,414–39,951` vs baseline `40,567–43,132`). Bloat bans skip `8,218–14,366` pairs (`1,129–1,262` banned entries) at zero alloc cost vs `4,558–5,347` (`501–561` entries) for compact bans. Moreover, every seed selects the exact same canonical root pair (`[[[0,1],2],[[1,[0,1]],2]]` `dl=16` vs `[0,1]` `arity=3, dl=6`). Accurate summary: *the bloat-lineage ban helped and the compact-lineage ban was neutral.*
2. **P2-2 — `H2a` passes at the whole-DAG base rate.** `run.py:207-211` and `sk_learner.py:1309-1361` report `0.940–1.000` vs threshold `0.35`, but on seed `33107` the identical criterion holds for **`92.2%` (`7,916/8,586`) of all admitted keys** (`92.05%` of non-`U_hard` keys admitted after the first `U_hard`) vs `94.55%` (`52/55`) for `U_hard`. All `45` evicted high-`dl` ancestors are Window-1 entries (starting at `eid=5`, `prim_leaves=2`, `dl=12`); `51/55` `U_hard` entries descend from one with `prim_leaves <= 3`. `any_evicted_anc_frac == evicted_high_dl_anc_frac` in `5/5` seeds. This records construction-path provenance, not counterfactual necessity; no base-rate control was registered.
3. **P2-3 — Real code defect (non-verdict-flipping, sound): dangling references inside compiled rules after eviction.** `_finalize_eviction` clears `rules[victim] = None` (`sk_learner.py:662`), but previously compiled raw bodies can still contain under-applied `("D", v)` atoms (`fkc031/sk_core.py:333,430`). Once `rules[v]` is `None`, `D_v` becomes an opaque constant (`fkc031/sk_core.py:263`) and canonicalization recurses until aborting with `lambda_depth`. `verify_tombstone_bfs` (`sk_learner.py:450-495`) checks only uncompiled parent edges, so it does not detect dangling compiled references. Verified per-seed `lambda_depth` abstains from `run.zip`:
   - `BOUNDED_RANDOM_EVICT`: `[1942, 2097, 1936, 1708, 871]` (`3.21–8.06%` of attempts)
   - `BOUNDED_FIFO_RECENT`: `[791, 249, 305, 817, 235]` (`0.73–2.58%`)
   - `BOUNDED_DUAL_TIER`: `[172, 249, 250, 163, 120]` (`0.16–0.31%`)
   - `BOUNDED_DL_COMPACT`: `[134, 117, 180, 33, 81]` (`0.04–0.23%`)
   - `LITERAL_DL_COMPACT` (no compiled rules): `[6, 4, 8, 2, 8]` (`0.00–0.02%`)
   - `BOUNDED_BACKBONE_TENURED` (evicts childless entries only): `[1, 1, 1, 1, 2]` (`0.00–0.01%`)
   - Unbounded / `STATIC`: `0–2` (diagnostic `FIXED_DL12`: `22–27`, `0.03%`).
   - Direct W6 end scan (seed `33107`): `17` active compiled entries in `BOUNDED_DL_COMPACT` reference `3` evicted rules; `52` in `BOUNDED_RANDOM_EVICT` reference `5`.
   - **Soundness & verdicts:** Never emits wrong keys (aborts cleanly; proof-DAG replay passes). Works *against* treatment in `H1a/b/c` and `H3a/b`; `0.2–0.3%` loss cannot close `H2b`'s `−47..−62` `rel_ge8` or `2–9 vs 100` `rel_ge6_ret` gap; `H2c` uses non-evicting `EXEC_PRIMSIZE`. However, it **confounds E2a cross-policy retention comparisons** (especially `RANDOM` and `FIFO`). **Preserved unpatched in frozen FKC-033 (`b18342d`) per non-retroactive freeze rule; queued as top fix for FKC-034.**
4. **P2-4 — Gains concentrate in the low-`dl` regime.** Every `U_hard` member has `dl <= 11`, and `BOUNDED_DL_COMPACT` (with `K_cap = 2,000` carried over from FKC-032 exploration) anneals to `dl_max = 11` in `5/5` seeds, making `u_hard_gen == u_hard_adm`. Deep reach drops: `rel_ge8_gen` is `313–328` vs `462–477` (`EXEC`) and `355–789` (`FIFO`); `rel_ge6_ret`, `rel_ge8_ret`, and `u5_a4_dl_ge12_ret` are all `0` in `5/5` seeds. Partially offsetting: `u5_a4_dl_ge12_gen` is `65–70` vs `35–36` (`UNBOUNDED_LAZY_EXEC`). In `E3`, compact entries cost much less to evaluate (`5,778–7,001` attempts vs `775–951`).
5. **P2-5 — `H1c` is sensitive to the static `dl` comparator.** Against the registered diagnostic twin `FIXED_DL12_UNBOUNDED`, `u_hard_adm` diffs are `[4, 2, 0, 7, 8]` (med `+4 < +10`) and `rel_ge6_gen` ratio med is `1.88×` (`< 3.0×`), so both legs would fail. `SCHED_DL_UNBOUNDED` is a degenerate comparator (`88%` duplicates, `u_hard = 6 < PRIM_BFS 12`).
6. **P2-6 — Non-independence across the 10 hypotheses (constraint 4).** The same five `BOUNDED_DL_COMPACT` runs serve as treatment in `8/10` hypotheses; `H1a`'s `u_hard_gen` and `u_hard_adm` legs are identical vectors; `H3b` divides `H3a`'s probe counts by `attempts`; `UNBOUNDED_LAZY_EXEC` is the comparator in `H1a`, `H2b`, `H3a`, `H3b`.
7. **P2-7 — `BOUNDED_BACKBONE_TENURED` remains functionally degenerate.** Zero victims had live children across all `11,347–14,466` evictions (`5/5` seeds); minimum victim age is exactly `500` (grace window) in `5/5` seeds (mean `500.00–748.56`), and fallback never fired. It operates as delayed FIFO rather than resolving FKC-032 `P2-5`.

## Disclosed P3 findings (`9` minor notes)

1. **`H3c` mechanics:** `FULL` vs `EARLY` med ratio `0.759×`, diff `−14` (`LITERAL`/`DUAL` twins agree: `−23`/`−24`). Utilization (`0.439–0.615`) mechanically tracks accessibility (`0.437–0.619`) under uniform sampling. `EARLY` is W6 survivors from W1–W3 (`sk_learner.py:1515`), not the end-of-W3 bank; `FULL` is strictly larger (conservative for the negative). `0/47` (`FULL`) and `0/39` (`EARLY`) `bsk7` hits on seed `33107` involved an operand with `prim_leaves <= 3`.
2. **`H2b` per-seed detail:** `rel_ge8_gen` `[266,261,263,271,266]`, `rel_ge6_ret` `[4,7,9,4,2]`; `u_hard` leg passes (`+26` med).
3. **`E1b` wall-clock overrun & replay exclusion:** Per-arm elapsed wall ranged `2.0002–2.5332 s` (CPU tracking wall) due to per-attempt deadline checking (`sk_learner.py:995`). `H1d(ii)` still holds cleanly via `LITERAL_DL_COMPACT` (`2.0002–2.0010 s`, zero overrun, wins by `+15..+21`). Wall-clock block is stripped during `--replay` (`verify.py:37`).
4. **`H1a` memory baseline & scope:** `BOUNDED_STATIC_SMALL` alone saves `65.0–67.3%`. Metric excludes `seen` and never-freed historical `bank` entries.
5. **Theorem `T3` implementation:** Parts 2 and 3 hold by policy construction; `rel6`/`rel8` minimum `dl` values are hardcoded constants (`sk_core.py:82-83`); `T3` and DAG replay use `assert` (`run.py:565,575`), aborting rather than recording failure.
6. **Dropped boundary pair:** Up to one popped pair per window is discarded if lazy-compile hits the pre-attempt budget cap (`sk_learner.py:861-866`).
7. **`E3a` edge values:** `UNBOUNDED_LAZY_EXEC` never reached `800` attempts on seed `33113` (`775` attempts → `matched_slice = None`); two zero-hit seeds produce ratio `inf`.
8. **Verifier coverage:** Proof-DAG replay checks seed `0` only using the same reducer; `verify.py` recomputes verdicts from aggregated record fields rather than raw key sets.
9. **`BOUNDED_DUAL_TIER` pre-full spill:** Displaces entries from core into reserve once `|core| == 1,500`, before total bank hits `2,000` (`sk_learner.py:750-770`); harmless since both tiers stay active.

## Verified clean

- `FKC-001` through `FKC-032` untouched (`git diff 5a0e42b HEAD` contains only `fkc033/`).
- Registrations committed in `488f95f` prior to code; code frozen in `b18342d` (`dirty=false`); all SHA-256 hashes verified.
- Strict information boundary: evaluator panels, Curry–Feys structural flags, and `CLASSIC_20` are read only during logging/evaluation, never by learners.
- `E2b` roots chosen strictly from Window-1 observable data; `DISJOINT_HIST_CTRL` overlap is `0` in `5/5` seeds.
- Strict `d×d` probes exclude `K`/`S` completely (`0` leaks), exclude W1–W6 histories and tried pairs, and respect `<= 300k` pre-attempt hard caps.
- All arm definitions, alloc ledgers, and 10 verdict rules match the frozen registry specifications.
