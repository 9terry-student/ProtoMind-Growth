# FKC-042 Official Experimental Results — Autonomous Development Through Acquired Knowledge

- **Phase:** `FKC-042` (`protomind_core` **v1.6.0**, pure untyped `{S, K}` combinatory logic, zero heterogeneous fusion)
- **Branch:** `research/protomind-fkc-042-autonomous-knowledge-dev`
- **Parent Phase (FKC-041, preserved immutably):** `054b3ffc02eff3097a0ae45a28ccb701a6b0a867` (strict registered-text tally `9/12`, archived coded tally `10/12`)
- **Prospective Registration Lock:** `978cab92eb41427efbcfdc74c61e1f3a71ddc55c` (`0` pre- or post-execution amendments)
- **Frozen Confirmatory Code Commit:** `969b21dcdfb4e78b0479b16f2a418d48feadc3f6` (`code_or_registry_dirty: false`, `dirty_files: []`)
- **Compute Mode & Environment:** `CPU_ONLY_ZERO_GRADIENT`, Python `3.13.2`, Windows 11, `--scale 1.0`
- **Confirmatory Seeds (`n = 7`, fresh primes):** `[42017, 42019, 42023, 42043, 42061, 42071, 42073]` (`[42013]` excluded pilot seed)
- **Official Tally (Strict Registered Text, per `MAJ-1`):** **`7 SUPPORTED / 3 NOT_SUPPORTED`** (`H2a`, `H3a` `NOT_SUPPORTED` strictly for incomplete independent verification in `verify.py` relative to registered prose; `H3b` `NOT_SUPPORTED` empirically)
- **Official Tally (Archived Coded Criteria):** **`9 SUPPORTED / 1 NOT_SUPPORTED`** (`H3b` `NOT_SUPPORTED`; `0` failures on any coded predicate)
- **Confirmatory Run Wall Time:** `2,356.864 s` inner (`E1`: `20.840 s`, `E2`: `808.137 s`, `E3`: `210.866 s`, `E4`: `1,316.693 s`; wrapper `2,358.69 s`)
- **Independent Verifier (`fkc042/verify.py --require-clean`):** `PASS` (`286.672 s` inner / `286.94 s` wrapper, `clean=True`, `replay=True` including live deterministic replay of `survival 42017`)
- **Historical Regressions (`fkc041`–`fkc036` detached `git -c core.autocrlf=false archive` snapshots):** `6/6 PASS` (`311.72 s`, all `rc=0`, `live_sha_ok=True`)
- **Archived Outputs (`fkc042/results/`):**
  - `run.zip` (`3,416,735 B`): `9e3be74b79deab26d3c381196be2fd37fe573e00fcbbcd20be9460c83508c7af`
  - `summary.json` (`11,895 B`): `fce585c028f55fbfd2418d1ebc81ec6a2c333f50e65239cf479c6f7c78e77321`
- **Independent Blind Review (`blind-review-fkc042`, `task_agent_mxg4vefr_h`):** **`PASS_WITH_DISCLOSURES`** (`0 CRITICAL / 1 MAJOR / 8 MINOR`). Full findings and Lead dispositions are recorded in `fkc042/REVIEW_RECORD.md`.

## 0. Mandatory Material Disclosures & Claim Boundaries

0. **Dual tally & `MAJ-1 (FKC-042)` (incomplete `verify.py` coverage of registered prose):** Following FKC-041 governance, the frozen confirmatory commit `969b21dcdfb4e78b0479b16f2a418d48feadc3f6` is preserved untouched with both tallies reported side by side. The independent blind review found `0 CRITICAL` issues and verified mechanism soundness, provenance, hashes, Wilcoxon `p`-values, and live reruns (`survival 42017`, `uniform 42017`), but flagged `MAJ-1`: the prose of `H2a` (`E2_…json:81`) and `H3a` (`E3_…json:59`) states that every metric is independently verified in `verify.py`, whereas `verify.py` omits checks for E2 `admitted_laws_non_proved` re-proof, `deductive_refuted_total`, `refuted_conjectures_admitted`, `missing_parent_laws`, `accounting_boundary_missing`, `direct_eval_demand_calls`, `UB`/`UC` primitive K/S, `UB` renamed BFS (`13,423` checks verified only from archived counters while `31,091` `LO_ITER + UR` checks are re-executed), `4` pre-existing `uniform` `cond_detach` records (`2` each in `42061` and `42073`), E3 `accounting_boundary_missing`, and replay of `643` `p24_min_eb` `ENTAILED_VERIFIED` traces (checked live in `run.py` with `0` failures, not archived). Strict registered-text tally is therefore **`7/10`** (`H2a`, `H3a`, `H3b` `NOT_SUPPORTED`); archived coded-criterion tally is **`9/10`** (`H3b` `NOT_SUPPORTED`).

1. **`H3b` is `NOT_SUPPORTED` (primary negative finding):** FKC-041's exploratory prospective law-anticipation signal was **not** confirmed against the extended-budget law-only control `LAW_ONLY_EXTENDED` on survival seeds (`UR` `[31, 12, 15, 5, 15, 14, 11]`, mean `14.71`, vs `LO_EXT` `[28, 15, 15, 3, 25, 16, 9]`, mean `15.86`; `UR > LO_EXT` on `3/7` seeds, exact one-sided Wilcoxon `p = 0.6875`). The frozen official run is preserved unchanged with `H3b = NOT_SUPPORTED`.
2. **Epistemic trichotomy (never conflate `UNESTABLISHED_WITHIN_BUDGET` with non-entailment):** Every equational entailment audit strictly separates `ENTAILED_VERIFIED` (replayable equational trace), `NOT_ENTAILED_ESTABLISHED` (independently verified Birkhoff countermodel against both the target minimal set and its un-subsumed union with base rules), and `UNESTABLISHED_WITHIN_BUDGET` (neither established under the finite search budget). `UNESTABLISHED_WITHIN_BUDGET` accounts for the majority of E2 conditional-detachment audits (`165/176` in survival, `174/279` in uniform), E2 `glr` audits (`227/274` in survival, `210/368` in uniform), E2 bridge audits (`43/92` in uniform), and E3 minimal-law entailment audits (`430–454/737` in survival, `127–134/157` in uniform).
3. **`H2b` criterion scope & zero open/downstream conditional propagation:** By preregistered definition, `H2b` counts detached ground equations not classified as `ENTAILED_VERIFIED` relative to `LAW_ONLY_ITER` (`NOT_ENTAILED_ESTABLISHED + UNESTABLISHED_WITHIN_BUDGET`). Under the stricter Birkhoff-countermodel-only subset (`NOT_ENTAILED_ESTABLISHED` alone), `survival` has `11` equations across **`3/7` seeds** (`[0, 4, 0, 0, 0, 4, 3]`, `p = 0.125`) and `uniform` has `105` across `6/7` seeds (`[25, 32, 16, 0, 12, 16, 4]`); the blind reviewer notes that `90` of the countermodels are `sk_reinterp_fresh_const` (a tool constant absent from `LAW_ONLY_ITER`). Across all `14` runs, `cond_detach_open = 0`, `cond_detach_fed_to_overlap = 0`, and `uc_minus_ur_min_count = 0`; detached ground equations did not seed additional open-law derivations.
4. **E2 `H2c` is policy- and cap-dependent:** `ground_law_overlap_expand` bridge participation occurred on `7/7` `uniform` seeds (`2–21` per seed, total `92`, all `source = crit_pair` — `91` in round `2`, `1` in round `3` per reviewer — of which `28` are `NOT_ENTAILED_ESTABLISHED`, `21` `ENTAILED_VERIFIED`, `43` `UNESTABLISHED_WITHIN_BUDGET`; counting `NOT_ENTAILED_ESTABLISHED` alone gives `6/7` seeds, `p = 0.0156`), and on `0/7` `survival` seeds because `UNIFIED_GL_BOTH` terminated after round `1` (`stop_reason = pool_cap`) on every survival seed at `max_pool_size_for_next_round = 800` (so `0` is forced structurally once round 1 hits `pool_cap`).
5. **E1 dual-parent probe uses synthetic `app_cache` re-binding on a stub core for steps 4–5:** Although driven solely through real `PersistentEndoState.update()` calls with zero duplicated supersession logic (`dual_parent_update_seq = [1, 0, 0, 0, 1]`), steps 4–5 rebind `app_cache` non-functionally to synthetic `eid`s to reach the reactivation branch (likely unreachable under a functional live cache; note saved in `e1.json`, not `summary.json`). Live multi-period `active_only` tracking is independently exercised on the probe core (`9,158` superseded LGG pairs, `0` mismatches, `0` superseded bucket entries).
6. **E3 `hypergeom_expected_at_lo_ext_card` clamps unscaled when `n_k <= |LO_EXT|` & `p24_min_eb` audit is 2-valued (`m42-4`):** In `fkc042/run.py:1518`, `hyp = ref_card * h_peb / n_k` if `n_k > ref_card` else `float(h_peb)` (`ref_card = len(lo_ext_new_ks)`). Because every `survival` seed has `|UR| < |LO_EXT|` (mean `1,550.6` vs `6,542.6`), `hyp` equals raw `hits_proved_edge_backed` on all `7` survival seeds and only downsamples `UR` on `uniform` seeds where `|UR| > |LO_EXT|` (`42019`, `42071`) and `UB` on all `7` uniform seeds. Separately, although `E3` secondary diagnostics describe the `p24_min_eb` entailment audit as 3-valued, `fkc042/run.py:1566, 1570` passes `enable_countermodel=False`, so it produces only `ENTAILED_VERIFIED` or `UNESTABLISHED_WITHIN_BUDGET` (`NOT_ENTAILED_ESTABLISHED` cannot occur there).
7. **E3 `mixed_edges = 0` across all 14 runs & incomplete derived LOO lineage (`m42-2`, `m42-3`):** In `classify_new_gks` (`protomind_core/core.py:1724-1740`), the synthetic 3-way check in E1 separates `all_edges_new`, `mixed_edges`, and `old_edges_only`. In the 14 confirmatory runs, `all_edges_new` accounts for `36,979/40,812` (`90.6%`) in survival and `11,762/12,772` (`92.1%`) in uniform, `old_edges_only` accounts for `3,833` (`9.4%`) and `1,010` (`7.9%`), and `mixed_edges = 0` (`0.0%`) throughout because every active ground key has `refcount = 1` and a single ever-edge under live execution (confirmed by reviewer on `survival 42017`). Furthermore, `H3a` leakage checks compare against the same sets used for classification (independent rerun confirms `0` leakage on `survival 42017`). In E3 LOO, `build_derived_lineage` (`fkc042/run.py:1073-1103`) traverses only final minimal laws, omitting parents subsumed in earlier rounds (reviewer measured `15/342` `UR`, `15/280` `LO`, `23/686` `UB` laws affected on `uniform 42017`), so `full_lineage_disjoint` can be slightly overcounted and is not re-checked by `verify.py`.
8. **E4 normal-form evaluation fallback (7 of 28,323 traces):** Across the 21 online-feedback runs (`28,323` traces total), `28,316` traces (`99.98%`) were checked directly via `eval_demand` normal-form parity, while `7` traces (`ENDO_BASE` `42061`: `1`; `ENDO_UNIFIED_FRESH` `42019`: `2`, `42043`: `2`; `ENDO_UNIFIED_CARRY` `42043`: `2`) used `verify_open_equiv_db` fallback (`nf_equiv_fallback`), all passing with `0` mismatches.
9. **E4 `H4b` does not isolate carrying and measures participation, not discovery yield (`m42-5`):** `ENDO_UNIFIED_FRESH` already exhibits derived-law trace hits on `7/7` seeds (`55–210`, mean `150.3`). Carrying derived laws (`ENDO_UNIFIED_CARRY`) significantly increased verified derived-law trace hits vs `ENDO_UNIFIED_FRESH` (`7/7` seeds, mean `247.7` vs `150.3`, `p = 0.007812`), while total `online_law_hits` showed a non-significant edge (`1,513.9` vs `1,420.9`, `4/7`, `p = 0.187500`), `discovered_unique` was slightly lower than `NO_FEEDBACK` (`4,334.0` vs `4,449.0`, `NO_FEEDBACK > CARRY` `6/7`, `p = 0.109375`, all discovery-count pairwise `p >= 0.1094`), saturation ratios (late/early) hovered slightly below `1.0`, and `endo_verifier_db_ops` (outside the allocation cap) increased `2.0x–15.8x` per seed (`5.4x` mean, `19.04M` vs `3.52M`). `summary.json` stores raw E4 arm arrays rather than precomputed pairwise Wilcoxon `p`-values (`m42-5`); the computed pairwise `p`-values are reported in Section 5 below.
10. **Small-sample resolution, unregistered uniform runner settings (`m42-8`), & security/pinning disclosures:** With `n = 7` seeds and zero-drop exact one-sided Wilcoxon signed-rank testing, the minimum attainable `p`-value is `2^-7 = 0.0078125` (rounded to `0.007812` in archive JSON), and a one-sample Wilcoxon on non-negative counts reduces to `2^-k`. Two minor runner settings were omitted from the registry JSONs: `uniform` runs add `500009` to sampling seeds (`fkc042/run.py:1473`) and force `policy_retain=False` (`fkc042/run.py:1154`; zero effect verified on `uniform 42017` live rerun). `VerifyCache` is an encapsulated non-dict handle rejecting raw dicts and subclasses, and is **not** claimed to be tamper-resistant against arbitrary in-process Python reflection. `protomind_core/verifier.py` line 1 retains `"v1.4.0"` because the file is pinned byte-for-byte (`362b75c360e7d160cb5b49df0906c78716cb42996d611698800d638b331af767`); `0` stale `"v1.4.0"`/`"v1.5.0"` strings remain in `protomind_core/{__init__,__main__,core}.py`.
11. **Provenance & bounded claims:** Core rules, lineage trackers, and entailment procedures are `EXTERNAL_RESEARCH_AGENT`; `{K, S}`, reduction, DAG tracking, and the 4-valued verifier are `HUMAN_SPECIFIED_PRIOR`; rollouts, ground/universal/derived laws, conditional Horn certs, and traces are `PROTOMIND_CORE_GENERATED`; anticipation overlap and descriptive statistics are `EVALUATOR_ONLY`. `full_lineage_disjoint` in E3 LOO reflects disjointness over tracked non-subsumed construction provenance, not proof of semantic independence. Additional probe-level caveats (`m42-1`, `m42-6`, `m42-7`, by-construction checks) are detailed in `fkc042/REVIEW_RECORD.md`.

## 1. Summary of Registered Hypotheses (`10` Hypotheses)

| ID | Study | Registered Requirement (Summary) | Official Measurement | Strict Text | Coded |
| --- | --- | --- | --- | --- | --- |
| `H1a` | E1 | Core v1.6.0 integrity, pinned `sk_engine`/`verifier`, `0` stale docstrings in editable files, `32/32` controls, `VerifyCache` rejection, `0` dual-patched `eval_demand` calls, `7/7` AST + live `accounting_boundary` (`MAJ-1`), split `discover_laws` evals (`m-5`), rewrite-`None` fallback vs budget-exhaust branch (`m-1`) | All booleans `True`, `32/32` controls, `pos_ctrl=7,097` / `zero_path=0`, `7/7` AST sites (`0` missing live), `874 + 633 = 1,507` exact split, `forced_none=3 == direct_apply=3` | `SUPPORTED` | `SUPPORTED` |
| `H1b` | E1 | Renamed (`+100`) BFS self-entailment (`0` shortcuts/failures), 3-valued adversarial checks, `update()`-driven dual-parent LGG `[1, 0, 0, 0, 1]`, live `active_only` invariants, complete `parent_laws` & lineage roundtrip, synthetic 3-way `classify_new_gks` | `renamed_bfs_checked=1,554` (`0` shortcut, `0` fail), 3 adversarial checks `True`, `seq=[1, 0, 0, 0, 1]` (steps 4–5 synthetic stub re-bind), `superseded_lgg_pairs=9,158` (`0` mis, `0` bucket sup.), `proved=341` / `lift=10`, roundtrip & edge cls `True` | `SUPPORTED` | `SUPPORTED` |
| `H2a` | E2 | Zero soundness, KS, refuted-conjecture, Horn cert, trace, countermodel, renamed BFS self-entailment, `parent_laws`, `accounting_boundary`, or direct `eval_demand` errors across all 14 runs (`m-3`, `m-4`, `m-6`) | `0` errors across all coded counters; `44,514` self-entailment renamed BFS checks (`31,091` `LO+UR` re-executed, `13,423` `UB` from archive); `verify.py` verified `37` horns, `455` cond, `92` bridge, `642` glr audits — partial `verify.py` coverage (`MAJ-1`) | **`NOT_SUPPORTED`** (`MAJ-1`) | `SUPPORTED` |
| `H2b` | E2 | `cond_detach_ground` produces `>= 1` proved ground eq absent from P16 `ever_seen_tier1` and not `ENTAILED_VERIFIED` vs `LAW_ONLY_ITER` on `>= 6/7` survival seeds (`p < 0.05`) | Survival `[9, 26, 10, 46, 9, 46, 30]` (`7/7`, `p = 0.007812`; split `11` `NOT_ENTAILED` on `3/7` + `165` `UNESTABLISHED`); uniform `[74, 58, 58, 0, 31, 54, 4]` (`105` `NOT_ENTAILED` + `174` `UNESTABLISHED`) | `SUPPORTED` | `SUPPORTED` |
| `H2c` | E2 | Under `max_pool_size_for_next_round = 800`, `ground_law_overlap_expand` is direct parent of `>= 1` round-`>= 2` non-expand minimal law in `UNIFIED_GL_BOTH` absent from `UNIFIED_GL_REDUCE` on `>= 6/7` uniform seeds (`p < 0.05`) | Uniform `[11, 12, 2, 16, 14, 21, 16]` (`7/7`, `p = 0.007812`; total `92`, all `crit_pair`: `21` `ENTAILED`, `28` `NOT_ENTAILED` on `6/7`, `43` `UNESTABLISHED`); survival `[0, 0, 0, 0, 0, 0, 0]` (`pool_cap` at round 1) | `SUPPORTED` | `SUPPORTED` |
| `H3a` | E3 | Zero trace, semantic, key-leakage, edge-leakage, non-P16-active ground step, LOO self-use, anticipation audit, or `accounting_boundary` errors across all 14 runs | All `9` coded error counters `= 0` (`996` ground eqs, `12,173` traces, `28` anticipation audits re-verified) — E3 ledger sweep & `643` `p24_min_eb` traces omitted from `verify.py` (`MAJ-1`) | **`NOT_SUPPORTED`** (`MAJ-1`) | `SUPPORTED` |
| `H3b` | E3 | Frozen P16 `UNIFIED_GL_REDUCE` strictly beats `LAW_ONLY_EXTENDED` on exact hits among `POST_FREEZE_EDGE_BACKED` P24 newly proved base laws on `>= 6/7` survival seeds (`p < 0.05`) | Survival `UR` `[31, 12, 15, 5, 15, 14, 11]` vs `LO_EXT` `[28, 15, 15, 3, 25, 16, 9]` (`3/7` wins, **`p = 0.6875`**); secondary: vs `LO_ITER` `5/7` (`p = 0.03125`), uniform vs `LO_EXT` `4/7` (`p = 0.0625`) | **`NOT_SUPPORTED`** | **`NOT_SUPPORTED`** |
| `H3c` | E3 | On uniformly sampled `ALL_EDGES_NEW` (`k = 300`) P24 ground eqs across survival seeds, `T2ab_T1 > T2ab` and `(T2ab_T1 - T2ab) > (LAW_ONLY_ITER - T2ab)` on `>= 6/7` seeds (`p < 0.05`) | `T1` gain `[24, 23, 25, 24, 27, 26, 25]` (`7/7`, `p = 0.007812`) vs `LO_ITER` gain `[7, 2, 6, 2, 1, 2, 3]` (`7/7`, `p = 0.007812`) | `SUPPORTED` | `SUPPORTED` |
| `H4a` | E4 | Zero DAG, alloc-cap (`<= 1,800,000`), online trace, NF parity, fallback-count, snapshot 5-key, `accounting_boundary`, or online-refresh `eval_demand` errors across all 28 runs | All `8` error counters `= 0` (`28,323` traces: `28,316` `eval_demand`, `7` `nf_equiv_fallback`; `53,799` unique laws) | `SUPPORTED` | `SUPPORTED` |
| `H4b` | E4 | In `ENDO_UNIFIED_CARRY`, derived (non-base) unified laws appear in `>= 1` verified online rewrite trace on `>= 6/7` survival seeds (`p < 0.05`) | `CARRY` `[287, 280, 336, 81, 245, 320, 185]` (`7/7`, `p = 0.007812`; secondary vs `FRESH` `[175, 137, 155, 55, 210, 158, 162]`: `7/7`, `p = 0.007812`) | `SUPPORTED` | `SUPPORTED` |
| **Total** | | | | **`7 / 10`** | **`9 / 10`** |

## 2. E1 — Core v1.6.0 Integrity & FKC-041 Remediations (`20.840 s`)

- **Pinned unchanged primitives:** `protomind_core/sk_engine.py` (`4782b82659c4c1f8551653f32489efcb2eba54ec311ce3a301355d5c1274deb0`) and `protomind_core/verifier.py` (`362b75c360e7d160cb5b49df0906c78716cb42996d611698800d638b331af767`, stdlib-only `{'enum', 'json'}`, lazy subprocess import leaves `core` and `sk_engine` unloaded).
- **Universal accounting boundary (`MAJ-1`):** AST scan located all `7` `cost_ledger` emitters in `protomind_core/core.py` (lines `2399`, `2921` method return, `4296`, `4683`, `5507`, `5802`, `6126`), all carrying `accounting_boundary`, with `0` missing keys on recursive traversal of live return values.
- **Split `discover_laws` accounting (`m-5`):** `probe_eval_calls = 874`, `ground_sub_eval_calls = 633`, `total = 1,507` (exact match to both `sk_unique_evals_delta` and dual-patched `eval_demand` count).
- **Behavioral remediation checks (`m-1`, `m-6`, `m-7`):** Rewrite-`None` forced path recorded `3` forced returns and `3` direct `_apply_ids` applications with budget-exhaustion `(None, False, 0, 0)` halting without fallback. Renamed (`+100`) BFS checked `1,554` laws (`0` `literal_member` shortcuts, `0` failures). Adversarial 3-valued tests confirmed `ENTAILED_VERIFIED`, `NOT_ENTAILED_ESTABLISHED` (Birkhoff countermodel), and `UNESTABLISHED_WITHIN_BUDGET`. Dual-parent `PersistentEndoState(support_policy='active_only', propagate_old_edges=True)` produced `[1, 0, 0, 0, 1]` via real `update()` calls (`g1 = ((2,4),6) = 3` evicted after step 2, `g2 = ((2,5),7) = 3`, `ck = ((2,v0),v1) = 3`; steps 4–5 synthetic `app_cache` re-binding). Live probe core tracked `9,158` superseded LGG pairs (`0` mismatches, `0` superseded bucket entries). Lineage roundtrip and `parent_laws` completeness passed (`341` proved, `10` lift).

## 3. E2 — Cross-Form Expansion, Conditional Detachment & Expanding Bridges (`808.137 s`, Frozen P16)

All `14` runs (`36` promoted tools per seed) executed `5` arms from the frozen P16 snapshot with `0` direct `eval_demand` calls.

| Policy | Arm | Mean New Min Laws | Rounds / Stop (7 seeds) | Total Verifier DB Ops | Mean Verifier DB Ops |
| --- | --- | ---: | --- | ---: | ---: |
| `survival` | `LAW_ONLY_ITER` | `1,472.6` | `3× rd2`, `4× rd1` (`pool_cap`) | `13,842,475` | `1,977,496.4` |
| `survival` | `LAW_ONLY_EXTENDED` | `6,542.6` | `7× rd2` (`pool_cap`) | `63,918,006` | `9,131,143.7` |
| `survival` | `UNIFIED_GL_REDUCE` | `1,550.6` | `3× rd2`, `4× rd1` (`pool_cap`) | `14,368,042` | `2,052,577.4` |
| `survival` | `UNIFIED_GL_BOTH` | `802.0` | `7× rd1` (`pool_cap`, `120` exp/seed) | `4,866,978` | `695,282.6` |
| `survival` | `UNIFIED_WITH_COND` | `1,550.6` | `3× rd2`, `4× rd1` (`pool_cap`) | `14,524,366` | `2,074,909.4` |
| `uniform` | `LAW_ONLY_ITER` | `290.6` | `7× rd3` (`max_rounds`) | `2,264,551` | `323,507.3` |
| `uniform` | `LAW_ONLY_EXTENDED` | `422.9` | `4× rd5 max_rounds`, `3× rd5 fixpoint` | `3,494,020` | `499,145.7` |
| `uniform` | `UNIFIED_GL_REDUCE` | `384.3` | `7× rd3` (`max_rounds`) | `2,874,217` | `410,602.4` |
| `uniform` | `UNIFIED_GL_BOTH` | `743.0` | `7× rd3` (`max_rounds`, `360` exp/seed) | `4,710,408` | `672,915.4` |
| `uniform` | `UNIFIED_WITH_COND` | `384.3` | `7× rd3` (`max_rounds`) | `3,182,834` | `454,690.6` |

Scoped discovery (`discover_scoped_knowledge`, total verifier DB ops `112,358,745` in survival and `167,731,881` in uniform) produced `16` verified `SINGLE_CTX_SUBST` conditional Horn rules in `survival` (`0` with `wrapper_extends_finite_domain`) and `21` in `uniform` (`2` with `wrapper_extends_finite_domain`).

| Audit Set | Policy | Total | `ENTAILED_VERIFIED` | `NOT_ENTAILED_ESTABLISHED` | `UNESTABLISHED_WITHIN_BUDGET` |
| --- | --- | ---: | ---: | ---: | ---: |
| `cond_detach_ground` new vs P16 `ever_seen_tier1` (vs `LO_ITER`) | `survival` | `176` | `0` | `11` | `165` |
| `cond_detach_ground` new vs P16 `ever_seen_tier1` (vs `LO_ITER`) | `uniform` | `279` | `0` | `105` | `174` |
| `UNIFIED_GL_BOTH` expand-seeded round-`>= 2` bridges (vs `UR`) | `survival` | `0` | `0` | `0` | `0` |
| `UNIFIED_GL_BOTH` expand-seeded round-`>= 2` bridges (vs `UR`) | `uniform` | `92` | `21` | `28` | `43` |
| `UNIFIED_GL_REDUCE` absent from `LAW_ONLY_EXTENDED` (vs `LO_EXT`) | `survival` | `274` | `33` | `14` | `227` |
| `UNIFIED_GL_REDUCE` absent from `LAW_ONLY_EXTENDED` (vs `LO_EXT`) | `uniform` | `368` | `98` | `60` | `210` |

Representative verified artifacts:
- **Conditional Horn (`survival 42017`):** `wrapper_invariance_right` (`SINGLE_CTX_SUBST`), `((v0 · 0) · 0) -> (((v0 · 0) · 0) · 0)`, antecedent support `9` (both antecedent and consequent universally `REFUTED`).
- **Detached ground eq not entailed by `LO_ITER` (`survival 42019`):** `((31 · 0) · 0) = 0` detached from `((v0 · 0) · 0) -> (((v0 · 0) · 0) · 0)` (`binding_tool = 31`); Birkhoff countermodel `sk_reinterp_fresh_const` (`31 -> S`, `rules_rechecked = 0`).
- **Expand-seeded bridge law not entailed by `UR` (`uniform 42017`):** `(((27 · 31) · 32) · v0) = v0` (`source = crit_pair`, round `2`); Birkhoff countermodel `sk_reinterp_shared_const` (`31 -> L9`, `rules_rechecked = 11`).

## 4. E3 — Prospective `P16 -> P24` Law Anticipation, Edge-Deduplicated Utilization & LOO (`210.866 s`)

### 4.1 Application-Edge Novelty & Prospective Law Anticipation (`H3b = NOT_SUPPORTED`)

New P24 canonical ground keys absent from P16 `ever_seen_tier1`:
- `survival` (`40,812` total): `36,979` `all_edges_new` (`90.6%`), `0` `mixed_edges`, `3,833` `old_edges_only` (`9.4%`). Newly proved base laws: `2,111` `proved_edge_backed`, `199` `proved_reexp_only` (`737` `min_edge_backed`, `104` `min_reexp_only`).
- `uniform` (`12,772` total): `11,762` `all_edges_new` (`92.1%`), `0` `mixed_edges`, `1,010` `old_edges_only` (`7.9%`). Newly proved base laws: `305` `proved_edge_backed`, `35` `proved_reexp_only` (`157` `min_edge_backed`, `25` `min_reexp_only`).

| Policy | Arm | Mean Pool Size | `proved_eb` Hits (Mean) | `proved_re` Hits (Sum) | Mean Precision | Mean Hits / 1M Ops | Mean `hyp` at `\|LO_EXT\|` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `survival` | `LAW_ONLY_ITER` | `1,472.6` | `13.00` | `22` | `0.011316` | `12.4455` | `13.00` (unscaled) |
| `survival` | `LAW_ONLY_EXTENDED` | `6,542.6` | `15.86` | `22` | `0.003286` | `2.7599` | `15.86` (unscaled) |
| `survival` | `UNIFIED_GL_REDUCE` | `1,550.6` | `14.71` | `22` | `0.012295` | `13.9438` | `14.71` (unscaled) |
| `survival` | `UNIFIED_GL_BOTH` | `802.0` | `12.57` | `23` | `0.016242` | `20.4489` | `12.57` (unscaled) |
| `uniform` | `LAW_ONLY_ITER` | `290.6` | `3.00` | `4` | `0.014206` | `12.3814` | `3.00` (unscaled) |
| `uniform` | `LAW_ONLY_EXTENDED` | `422.9` | `3.00` | `4` | `0.010081` | `8.9065` | `3.00` (unscaled) |
| `uniform` | `UNIFIED_GL_REDUCE` | `384.3` | `4.00` | `4` | `0.013650` | `11.8484` | `3.75` |
| `uniform` | `UNIFIED_GL_BOTH` | `743.0` | `4.00` | `4` | `0.005903` | `6.5790` | `2.18` |

Per-seed `proved_edge_backed` exact hits (seeds `42017, 42019, 42023, 42043, 42061, 42071, 42073`):
- `survival`: `LO_ITER` `[28, 10, 12, 3, 15, 14, 9]`, `LO_EXT` `[28, 15, 15, 3, 25, 16, 9]`, `UR` `[31, 12, 15, 5, 15, 14, 11]`. Primary `UR > LO_EXT`: `3/7`, **`p = 0.6875`** (`NOT_SUPPORTED`). Secondary `UR > LO_ITER`: `5/7`, `p = 0.03125` (at nearly matched mean pool sizes `1,550.6` vs `1,472.6`, higher mean precision `0.0123` vs `0.0113` and `0.0033` for `LO_EXT`).
- `uniform`: `LO_ITER` `[5, 2, 7, 3, 1, 1, 2]`, `LO_EXT` `[5, 2, 7, 3, 1, 1, 2]`, `UR` `[5, 5, 7, 4, 2, 3, 2]`. Secondary `UR > LO_EXT`: `4/7`, `p = 0.0625`.
- **Entailment audits:** Of `UR`-only anticipated `proved_edge_backed` laws, `survival` (`21` total) split `10` `ENTAILED_VERIFIED`, `1` `NOT_ENTAILED_ESTABLISHED`, `10` `UNESTABLISHED_WITHIN_BUDGET`; `uniform` (`7` total) split `0` `ENTAILED_VERIFIED`, `4` `NOT_ENTAILED_ESTABLISHED`, `3` `UNESTABLISHED_WITHIN_BUDGET`. Across all P24 `min_edge_backed` laws, `survival` (`737`) had `307` `ENTAILED_VERIFIED` / `430` `UNESTABLISHED` under `LO_EXT` vs `283` / `454` under `UR`; `uniform` (`157`) had `23` / `134` under `LO_EXT` vs `30` / `127` under `UR`.
- **Interpretation:** Under expanded law-only search (`4.2x` larger pool, `4.4x` more ops in survival), `LAW_ONLY_EXTENDED` catches slightly more future edge-backed laws in raw count (`15.86` vs `14.71`) and verifies more entailments (`307` vs `283`), though at `3.7x` lower precision (`0.0033` vs `0.0123`) and `5.1x` fewer hits per 1M verifier ops (`2.76` vs `13.94`). `UR`'s edge over `LO_ITER` at matched rounds reflects compact higher-density retrieval rather than exclusive reach unavailable to deeper law-only expansion.
- **Detached conditional ground-equation hits in P24:** `0/7` in `survival`; `1` hit in `uniform` (seed `42061`).

### 4.2 Edge-Deduplicated Uniformly Sampled Coverage & Full-Lineage LOO (`H3c = SUPPORTED`)

| Slice (mean covered / sample) | `T2ab` | `LAW_ONLY_ITER` | `UNIFIED_GL_REDUCE` | `T2ab_T1` | `UNIFIED_GL_REDUCE_T1` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `survival` `all_edges_new` (`n=300`) | `101.6` (`33.9%`) | `104.9` (`35.0%`) | `105.0` (`35.0%`) | `126.4` (`42.1%`) | `135.7` (`45.2%`) |
| `survival` `old_edges_only` (`n=200`) | `33.7` (`16.9%`) | `44.3` (`22.1%`) | `44.6` (`22.3%`) | `44.9` (`22.4%`) | `59.0` (`29.5%`) |
| `survival` P16 LOO (`n=200`, `disj`) | `67.4` (`25.4`) | `68.7` (`26.6`) | `68.7` (`26.6`) | `93.4` (`51.4`) | — |
| `uniform` `all_edges_new` (`n=300`) | `38.4` (`12.8%`) | `40.0` (`13.3%`) | `41.0` (`13.7%`) | `78.7` (`26.2%`) | `85.9` (`28.6%`) |
| `uniform` `old_edges_only` (`n=107–168`) | `7.3` (`5.1%`) | `9.1` (`6.4%`) | `9.1` (`6.4%`) | `11.4` (`7.9%`) | `13.3` (`9.2%`) |
| `uniform` P16 LOO (`n=200`, `disj`) | `25.3` (`6.0`) | `26.3` (`6.1`) | `26.3` (`6.1`) | `64.6` (`45.3`) | — |

On `survival` `all_edges_new`, `T2ab_T1` outperformed `T2ab` on `7/7` seeds (`+24` to `+27`, `p = 0.007812`) and exceeded the `LAW_ONLY_ITER` gain (`+1` to `+7`) on `7/7` seeds (`p = 0.007812`). The same held on `uniform` (`p = 0.007812` for both). Removing `old_edges_only` re-expressions did not inflate prior-knowledge failure: `old_edges_only` had lower baseline `T2ab` coverage than `all_edges_new` in both policies.

## 5. E4 — Longitudinal `P1..P24` Development Under a Stable Core (`1,316.693 s`, Survival)

| Arm (7 seeds, cap `1,800,000` allocs) | Mean Discovered | Mean Bank | Mean `exec_allocs` | Mean Online Hits | Mean Evals Saved | Mean Derived Trace Hits | Mean Verifier DB Ops | Mean Sat. Disc / Edges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `NO_FEEDBACK` | `4,449.0` | `6,475.4` | `1,799,323.6` | `0.0` | `0.0` | `0.0` | `0.0` | `0.9491 / 1.0754` |
| `ENDO_BASE` | `4,315.4` | `6,277.0` | `1,798,954.6` | `1,221.7` | `1,039.7` | `0.0` | `494,791.9` | `0.8877 / 0.9838` |
| `ENDO_UNIFIED_FRESH` | `4,395.4` | `6,376.4` | `1,799,273.1` | `1,420.9` | `1,175.4` | `150.3` | `3,519,896.3` | `0.8965 / 1.0133` |
| `ENDO_UNIFIED_CARRY` | `4,334.0` | `6,290.1` | `1,799,709.6` | `1,513.9` | `1,236.1` | `247.7` | `19,043,176.1` | `0.8590 / 0.9973` |

- **Mean `promoted_count`:** `36.0` on every seed in every arm. Fallback parity: `online_uncached_rewrite_fallback_calls == online_uncached_rewrite_none` on all `28` runs (means `28.6` `BASE`, `40.1` `FRESH`, `41.6` `CARRY`).
- **Derived-law accumulation in `ENDO_UNIFIED_CARRY`:** `carried_laws_out_count` grew across refresh checkpoints `P4 -> P20` to `[8005, 6258, 11203, 959, 12216, 11038, 4584]` (`carried_laws_in_count` at `P20`: `[2259, 2267, 2924, 295, 3954, 2763, 1580]`), driving `derived_law_trace_hits` totals led by `crit_pair` (`1,340` vs `747` in `FRESH`), `ground_law_overlap_reduce` (`278` vs `147`), `refutation_spec` (`148` vs `160`), `erase_lift` (`36` vs `28`), and `law_lgg` (`4` vs `5`).
- **Key one-sided Wilcoxon pairwise tests:**
  - `derived_law_trace_hits`: `CARRY > FRESH` `7/7` (`p = 0.007812`), `CARRY > BASE` `7/7` (`p = 0.007812`), `FRESH > BASE` `7/7` (`p = 0.007812`).
  - `online_law_hits`: `CARRY > BASE` `7/7` (`p = 0.007812`), `FRESH > BASE` `6/7` (`p = 0.015625`), `CARRY > FRESH` `4/7` (`p = 0.187500`).
  - `discovered_unique`: `NO_FEEDBACK > CARRY` `6/7` (`p = 0.109375`), `FRESH > BASE` `5/7` (`p = 0.109375`), `CARRY > FRESH` `2/7` (`p = 0.890625`).
- **Mean `P4 -> P24` trajectories `(discovered, seen_edges, active_T1, base_min, online_hits)`:**
  - `NO_FEEDBACK`: `P4(1290, 3267, 758, 30.1, 0)` | `P12(2601, 10742, 5587, 183.1, 0)` | `P16(3214, 14709, 8259, 248.3, 0)` | `P24(4449, 22672, 13699, 365.6, 0)`
  - `ENDO_BASE`: `P4(1290, 3267, 758, 30.1, 0)` | `P12(2557, 10871, 5815, 192.0, 181)` | `P16(3194, 15025, 8689, 261.9, 510)` | `P24(4315, 22484, 13743, 376.4, 1222)`
  - `ENDO_UNIFIED_FRESH`: `P4(1290, 3267, 758, 30.1, 0)` | `P12(2599, 10862, 5738, 187.4, 217)` | `P16(3237, 15027, 8610, 258.4, 580)` | `P24(4395, 22691, 13833, 371.7, 1421)`
  - `ENDO_UNIFIED_CARRY`: `P4(1290, 3267, 758, 30.1, 0)` | `P12(2597, 10853, 5733, 188.7, 219)` | `P16(3222, 14992, 8610, 256.9, 604)` | `P24(4334, 22521, 13846, 379.4, 1514)`
