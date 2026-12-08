# FKC-033 execution state

Executed and verified on `2026-12-08 KST` on branch `research/protomind-fkc-033-knowledge-organization`, descended from preserved FKC-032 commit `5a0e42b858083ed9d8354eb318fd6df7b2fba549`. Prospective registrations (`fkc033/registry/*.json`, `REGISTRATION_SHA256SUMS`, `AGENTS.md`, `.gitattributes`, `__init__.py`) were locked in local commit `488f95fc23955e1e4c5fe4d24926816c82135730` before implementation. Implementation (`sk_core.py`, `sk_learner.py`, `run.py`, `verify.py`) was frozen in local commit `b18342d0f4ee4618f219d0196acc4a8ce0eeb60c` (`code_or_registry_dirty: false`) prior to confirmatory execution. `FKC-001` through `FKC-032` remain strictly untouched.

## Predecessor preservation (`FKC-032`, completed & verified)

| Destination | Identifier / Path | Integrity check |
| --- | --- | --- |
| GitHub branch | `research/protomind-fkc-032-functional-organization` (`5a0e42b858083ed9d8354eb318fd6df7b2fba549`) | Pushed & verified |
| Google Drive mirror | `G:\내 드라이브\ProtoMind-Archive\protomind_fkc_032_5a0e42b` (`18` files + `fkc032_5a0e42b_full.zip` `129,495` B, SHA-256 prefix `dd40565b…`) | Re-read hash check passed |
| Google Drive API | `FKC-032_FINAL_5a0e42b_SHA256SUMS.txt` (file id `1ov-2plMjFikg_5aXFEfyGxDUFryPgheZ`) | Re-fetched & matched verbatim |

## FKC-033 study status (single-process CPU, `0` GPU / `0` gradient)

| Study / artifact | Registration | Status | Wall (s) | Outcome |
| --- | --- | --- | ---: | --- |
| Panels + Theorem `T3` | `registry/E1_ORGANIZATION_DECOMPOSITION.json` | Completed & verified | `0.57` | `U_hard = 350`, `U5_a4_dl_ge12 = 5,210`, `RawSK_{<=7} = 1,261`; `T3`: `0` violations across panels and runs. |
| E1a. Knowledge organization decomposition (`9` arms × `5` seeds + `PRIM_BFS`) | `registry/E1_ORGANIZATION_DECOMPOSITION.json` | Completed & verified | `200.35` | `H1a`, `H1b`, `H1c`, `H1d(i)` **SUPPORTED** (`P2-3`, `P2-4`, `P2-5`, `P2-6`). |
| E1b. Interleaved `2.0 s` wall-clock matching (`4` arms × `5` seeds + `PRIM_BFS`) | `registry/E1_ORGANIZATION_DECOMPOSITION.json` | Completed & verified | `44.40` | `H1d(ii)` **SUPPORTED** (`LITERAL_DL_COMPACT` med `40` vs `22`, zero overrun; `BOUNDED_DL_COMPACT` med `37`). |
| E2a. Stepping-stone provenance & retention controls (`4` arms × `5` seeds) | `registry/E2_FORGETTING_AND_LINEAGES.json` | Completed & verified | `105.15` | `H2a` **SUPPORTED** (`P2-2` base rate `92.2%`); `H2b` **NOT_SUPPORTED** (`rel_ge8` `266` vs `318`, `rel_ge6_ret` `4` vs `100`, despite exploratory `U_hard = 59`). `P2-3` defect & `P2-7` delayed-FIFO note. |
| E2b. Disjoint W1-observable lineage knockouts (`R_BLOAT`, `R_COMPACT`) | `registry/E2_FORGETTING_AND_LINEAGES.json` | Completed & verified | `88.34` | `H2c` **SUPPORTED** (`overlap = 0` in `5/5`), **w/ `P2-1`:** `R_COMPACT` neutral (`[0,0,−2,0,0]`), `R_BLOAT` ban *helped* (`[−5,−10,−4,−9,−8]`). |
| E3. Strict `d×d` probes (`E3a`/`E3b`), W7 continuation (`E3c`), `D4` classics | `registry/E3_CUMULATIVE_CAPABILITY.json` | Completed & verified | `37.17` | `H3a`, `H3b` **SUPPORTED**; `H3c` **NOT_SUPPORTED** (gate passed: util min `0.439 >= 0.15`; `FULL` med `47` vs `EARLY` `58`). `0` `K`/`S` leaks. |
| **Total confirmatory run** | All 3 registries | Completed & verified | **`476.46`** | **`8` SUPPORTED, `2` NOT_SUPPORTED, `0` UNINFORMATIVE**; zero budget overshoot; `tombstone_bfs=OK`; `provenance=CLEAN_EXACT`. |

## Failure, fix, regression, and review ledger

- **Cancelled inline pilot task (cost log):** `task-01a254fd-be2a-7729-8d14-eb206e7cfab3.mixdog-15~7` cancelled after `46m 6s` (exit `137`). Root cause: throwaway inline `probe_dd` omitted `rules=lr.rules` when calling `eval_demand`, looping with `cost = 0` on compiled `("D", eid)` nodes. Prevented in `fkc033/sk_learner.py` `run_strict_dd_probe` via `rules=rules`, `assert cost > 0`, and 256-rejection fallback to exact enumeration.
- **Pre-freeze fixes (applied to `fkc033/sk_learner.py` before commit `b18342d`):**
  1. `SparseBucketPairScheduler`: replaced naive `[row_idx, col_idx]` cursor (which skipped `(old_a, new_b)` pairs when `kb` grew) with `fkc032`'s exact growing-rectangle frontier (`SCHEDULER_EXACT_OK 49 25`).
  2. `SKLearner._mature_tenured`: fixed 1-admission off-by-one (`cur_seq` → `admit_seq + 1`) to match registered `(next_eid - eid) >= 500` (`bb_victim_min_age == grace` verified).
- **Pre-freeze unit, smoke, & determinism checks:**
  - `python -m py_compile fkc033/{sk_core,sk_learner,run,verify}.py` — exit `0`.
  - Dual `--scale 0.02 --skip-wall` runs (`10.26 s`, `10.39 s`) + `fkc033.verify --allow-dirty --replay` — **EXACT MATCH**.
  - `--scale 0.02` with `E1b` wall-clock (`13.09 s`) + post-edit smoke (`10.31 s`, `bb_victim_min_age = [10,10,10,10,10]`) — **OK**.
- **Confirmatory run & strict verifier (without `--allow-dirty`):**
  - `task-01a2552c-488d-76df-90d4-80052fd4171b.mixdog-30~9` — exit `0`, `476.46 s` (`7m 59s` task wall), run alone for `E1b` timing fairness.
  - `python -u -m fkc033.verify fkc033/results` — `FKC-033 VERIFY OK | U_hard=350 | U5_dl>=12=5210 | T3=0viol | DAGs[EXEC=110(va=1621), LITE=106(va=1582), BOUN=151(va=1402), LITE=136(va=1277)] | strict_budgets=OK | tombstone_bfs=OK | strict_dd_no_KS=OK | provenance=CLEAN_EXACT | 10/10 independent verdicts match`.
- **Prior-phase regressions (all exit `0`):**
  - `python -u -m fkc032.verify` — `FKC-032 VERIFY OK` (all 10 frozen verdicts intact)
  - `python -u -m fkc031.verify` — `FKC-031 VERIFY OK` (all 11 frozen verdicts intact)
  - `python -u -m fkc030.verify` — `FKC-030 VERIFY OK` (all 12 frozen verdicts intact)
  - `python -u -m fkc029.verify` — `FKC-029 VERIFY OK` (all 8 frozen verdicts intact)
  - `python -u -m fkc028.verify` — `Primitive scope: 523`, `60/60` balanced certified
  - `python -u -m pytest fkc002 -q` — `18 passed in 6.58s`
- **Independent blind review (`fkc033-blind-review`, closed):** **PASS_WITH_DISCLOSURES** (`0` P0, `0` P1, `7` P2, `9` P3). Post-freeze disclosed defect **`P2-3`** (dangling `("D", v)` references inside compiled rules after eviction causing `lambda_depth` aborts; zero unsound keys, zero verdict flips) is **intentionally left unpatched** in frozen commit `b18342d` to preserve non-retroactive reproducibility; queued for `FKC-034`.

## Pending preservation actions (awaiting explicit user confirmation)

- [ ] Local finalization commit for `fkc033/results/` and `fkc033/{RESULTS,REVIEW_RECORD,EXECUTION_STATE,RESUME_HANDOFF}.md`
- [ ] `git push` branch `research/protomind-fkc-033-knowledge-organization` to GitHub
- [ ] Google Drive archive mirror (`G:\내 드라이브\ProtoMind-Archive\protomind_fkc_033_<sha>`) + zip + manifest + re-read SHA-256 verification
- [ ] Google Drive API checksum file upload + independent re-fetch verification
