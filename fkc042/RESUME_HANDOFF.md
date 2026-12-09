# FKC-042 Resume & Handoff Guide

- **Current Phase:** `FKC-042` (`protomind_core` **v1.6.0**) — **COMPLETE & PRESERVED** on branch `research/protomind-fkc-042-autonomous-knowledge-dev`.
- **Immutable Anchors:**
  - Parent FKC-041 commit: `054b3ffc02eff3097a0ae45a28ccb701a6b0a867` (`9/12` strict text, `10/12` coded)
  - FKC-042 registration lock: `978cab92eb41427efbcfdc74c61e1f3a71ddc55c`
  - FKC-042 frozen code commit: `969b21dcdfb4e78b0479b16f2a418d48feadc3f6` (`code_or_registry_dirty: false`)
  - Pinned unchanged primitives: `protomind_core/sk_engine.py` (`4782b826…`), `protomind_core/verifier.py` (`362b75c3…`)
  - Archived official `fkc042/results/run.zip` (`3,416,735 B`): `9e3be74b79deab26d3c381196be2fd37fe573e00fcbbcd20be9460c83508c7af`
- **Official Verdicts:** Strict registered text **`7 SUPPORTED / 3 NOT_SUPPORTED`** (`H2a`, `H3a` per `MAJ-1`; `H3b` empirical) | Archived coded criteria **`9 SUPPORTED / 1 NOT_SUPPORTED`** (`H3b`).
- **Blind Review:** `blind-review-fkc042` (`task_agent_mxg4vefr_h`) -> **`PASS_WITH_DISCLOSURES`** (`0 CRIT / 1 MAJ / 8 MIN`). See `fkc042/REVIEW_RECORD.md`.
- **Never Modify:** `fkc001/`–`fkc042/` directories, registrations, archived results, verdicts, `protomind_core/sk_engine.py`, or `protomind_core/verifier.py`. Branch `FKC-043` from the final `FKC-042` commit.

## Reproduction & Verification Commands

Run from `repo/` (`CPU_ONLY_ZERO_GRADIENT`, Python `3.13.2`):

```bash
# Strictly verify preserved FKC-042 confirmatory archive (~287 s, includes live replay of survival 42017)
python -B -u -m fkc042.verify --results-dir fkc042/results --require-clean

# Re-run full confirmatory suite (~2,357 s) into an alternate directory (do not overwrite fkc042/results)
python -B -u -m fkc042.run --scale 1.0 --out-dir ../fkc042_repro
```

To verify historical phases `fkc041`–`fkc036` unchanged, export each frozen commit via `git -c core.autocrlf=false archive <sha>` into a fresh temporary directory and run that phase's standalone verifier.

## Key Verified Findings Entering FKC-043

1. **Law anticipation falsified against extended law-only budget (`H3b = NOT_SUPPORTED`):** On survival seeds, `UNIFIED_GL_REDUCE` (`mean 14.71`, `[31, 12, 15, 5, 15, 14, 11]`) did not beat `LAW_ONLY_EXTENDED` (`mean 15.86`, `[28, 15, 15, 3, 25, 16, 9]`; `3/7`, `p = 0.6875`). `UR` only beat matched-round `LO_ITER` (`5/7`, `p = 0.03125`) with higher precision (`0.0123` vs `0.0033` for `LO_EXT`) and hits/1M ops (`13.94` vs `2.76`).
2. **Prospective `T1` compositional gain survives strict edge deduplication & uniform sampling (`H3c = SUPPORTED`):** On `ALL_EDGES_NEW` (`k = 300`), `T2ab_T1` beats `T2ab` by `+24` to `+27` per seed in survival (`33.9% -> 42.1%`, `7/7`, `p = 0.007812`) and `12.8% -> 26.2%` in uniform, far exceeding `LAW_ONLY_ITER`'s gain (`+1` to `+7`). `old_edges_only` re-expressions (`9.4%` survival, `7.9%` uniform) actually had lower baseline coverage than `all_edges_new`.
3. **Conditional Horn detachment is real for ground equations, but inert downstream (`H2b = SUPPORTED` w/ disclosures):** `176` new ground eqs in survival (`11` `NOT_ENTAILED_ESTABLISHED` on `3/7` seeds `p = 0.125`, `165` `UNESTABLISHED_WITHIN_BUDGET`; `90` total countermodels via `sk_reinterp_fresh_const`) and `279` in uniform (`105` `NOT_ENTAILED`, `174` `UNESTABLISHED`), but `cond_detach_open = 0`, `fed_to_overlap = 0`, and `UC - UR = 0` in all `14` runs, and only `1` P24 hit across `14` runs (`uniform 42061`).
4. **Expanding overlap creates genuine round-`>= 2` bridges when `pool_cap` allows (`H2c = SUPPORTED`):** `7/7` uniform seeds (`2–21`, total `92`, all `crit_pair`; `28` `NOT_ENTAILED_ESTABLISHED` on `6/7` seeds `p = 0.0156`, `21` `ENTAILED_VERIFIED`, `43` `UNESTABLISHED_WITHIN_BUDGET`). Survival is structurally `0/7` because `UNIFIED_GL_BOTH` stops at round 1 under `max_pool_size_for_next_round = 800`.
5. **Carrying derived laws increases reuse without raising discovery yield and drives CPU cost (`H4b = SUPPORTED`):** `ENDO_UNIFIED_CARRY` raised `derived_law_trace_hits` over `ENDO_UNIFIED_FRESH` on `7/7` seeds (`mean 247.7` vs `150.3`, `p = 0.007812`), while `discovered_unique` did not increase (`4,334.0` vs `4,449.0` `NO_FEEDBACK`, `p = 0.109375`), `carried_laws_out_count` ballooned to `959–12,216` by `P20`, and `endo_verifier_db_ops` rose `2.0x–15.8x` (`mean 19.04M` vs `3.52M`). If future phases optimize runtime, carried derived-law management/verification is the #1 bottleneck (`E4` was `1,316.7 s` = `55.9%` of the confirmatory run).

## Prioritized FKC-043 Remediation Backlog

- **`MAJ-1`:** Match `H2a`/`H3a` registered prose verbatim to `verify.py`, and expand `verify.py` to cover `UB`/`UC` primitive K/S and renamed BFS, all detached ground equations (including pre-existing ones), E2/E3 `cost_ledger` sweeps, `parent_laws` checks, `p24_min_eb` archived traces, and direct verification of emitted `admitted_laws`.
- **`m42-1`–`m42-8`:** Assert exact `(fi, ai)` and pre-`_apply_ids` placement in rewrite-`None` probe (`m42-1`); build `build_derived_lineage` over the full pre-subsumption derivation DAG and verify it (`m42-2`); compute leakage checks directly from raw `app_cache` snapshots (`m42-3`); enable countermodels (or label 2-valued) on `p24_min_eb` (`m42-4`); emit full E4 pairwise Wilcoxon matrix in `summary.json` (`m42-5`); enforce `found_count >= expected_min` in `find_missing_boundaries` (`m42-6`); align `verify.py` E1 probes with `run.py` (`m42-7`); register `uniform` `pol_off`/`policy_retain` explicitly and drop the unused `TypeError` branch on cache rejection (`m42-8`).
