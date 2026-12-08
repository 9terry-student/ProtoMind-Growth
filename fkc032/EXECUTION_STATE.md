# FKC-032 execution state

Executed and verified on `2026-12-08 KST` on branch `research/protomind-fkc-032-functional-organization`, descended from preserved FKC-031 commit `c60d163ba121fb2838e3ffb04beeffc998611869`. Prospective registrations (`fkc032/registry/*.json`, `REGISTRATION_SHA256SUMS`, `AGENTS.md`, `.gitattributes`, `__init__.py`) were locked in local commit `5f44df186ed0b4a10c61b56ea870c8549a7ead5b` before implementation. Implementation (`sk_core.py`, `sk_learner.py`, `run.py`, `verify.py`) was frozen in local commit `21dab6be1b63a05f82c9ca4f9ff21b1131bf7dc9` (`code_or_registry_dirty: false`) prior to confirmatory execution. `FKC-001` through `FKC-031` remain strictly untouched.

## Predecessor preservation (`FKC-031`, completed & verified)

| Destination | Identifier / Path | Integrity check |
| --- | --- | --- |
| GitHub branch | `research/protomind-fkc-031-developmental-value` (`c60d163ba121fb2838e3ffb04beeffc998611869`) | Pushed & verified (`run.zip` `76,249` B `e50e96a3…`, `summary.json` `9,015` B `51a4d615…`) |
| Google Drive mirror | `G:\내 드라이브\ProtoMind-Archive\protomind_fkc_031_c60d163` (`18` files + `fkc031_c60d163_full.zip` `142,721` B, SHA-256 `48d21d59743458a5a718e88e7d940fa8f74d834e74b5688d9f19fd527300b171` + `FKC-031_c60d163_MANIFEST.json` SHA-256 `b70586d740c084c20dab31e32505fef55ac172db4e478572e7d189a0430cd1ae` + `SHA256SUMS_ALL.txt`) | Full re-read hash check passed |
| Google Drive API | `FKC-031_FINAL_c60d163_SHA256SUMS.txt` (file id `1INeSgIpEqbH4JXudO54MexGuYR4miHld`, account `qazwdx2929@gmail.com`) | Re-fetched & matched verbatim |

## FKC-032 study status (single-process CPU, `0` GPU / `0` gradient)

| Study / artifact | Registration | Status | Wall (s) | Outcome |
| --- | --- | --- | ---: | --- |
| Panels + Theorem `T2` | `registry/E1_FUNCTIONAL_CLASSES_AND_LINEAGES.json` | Completed & verified | `0.56` | `U_hard = 350` (complements `350/116/61/67`), `RawSK_{<=7} = 1,261`, `T2`: `0` basis violations, `0/5,639` non-dup in `U5_a4`. |
| E1a. Baselines & 4 structural-class ablations | `registry/E1_FUNCTIONAL_CLASSES_AND_LINEAGES.json` | Completed & verified | `74.73` | `H1a`, `H1b` **SUPPORTED** (w/ **P2-1** disclosure: `NO_DUP`/`NO_REORD`/`NO_RNEST` share one `64`-entry closure collapse). |
| E1b. Strictly W1-observable lineage knockouts (`R3`, `R4`) | `registry/E1_FUNCTIONAL_CLASSES_AND_LINEAGES.json` | Completed & verified | `153.18` | `H1c`, `H1d` **NOT_SUPPORTED** (w/ **P2-2** disclosure: pruning `R3` gained `+6` med `U_hard` vs `−3` for random control). |
| E2. Unbiased uniform frozen transfer probes (`s=10, s=11, bank, pl=9`) | `registry/E2_INFORMATIVE_CUMULATIVE_TRANSFER.json` | Completed & verified | `31.84` | `H2a` **SUPPORTED** (`2.00×`, `+50`, w/ **P2-3**); `H2b` **NOT_SUPPORTED**; `H2c` **NOT_SUPPORTED** (w/ **P2-4** floor). `0` `UNINFORMATIVE` primary verdicts (`E2a_LITERAL_S10` twin `UNINFORMATIVE`). |
| E3 & D1–D4. Bounded working-bank retention (`K_cap = 2,000`) | `registry/E3_BOUNDED_RETENTION_AND_ORGANIZATION.json` | Completed & verified | `171.82` | `H3a`, `H3b`, `H3c` **NOT_SUPPORTED** (w/ **P2-5**, **P2-6**). Exploratory: `BOUNDED_DL_COMPACT` reached `U_hard = 52`, `U5_a4 = 132`, `bsk7 = 1,830`, `rel>=6 = 668`, `17/20` classics at `21,073` peak nodes. |
| **Total confirmatory run** | All 3 registries | Completed & verified | **`432.53`** | `3` **SUPPORTED**, `7` **NOT_SUPPORTED**, `0` **UNINFORMATIVE**; zero budget overshoot; `tombstone_bfs=OK`. |

## Failure, fix, regression, and review ledger

- **Pre-freeze fixes (applied to `fkc032/sk_learner.py` before commit `21dab6b`):**
  1. `SKLearner._evict_one` (`dl_compact`): fixed `heapq.heappop(self.dl_heap)` 4-tuple unpack (`_, _, _, victim`).
  2. `build_panels`: changed `u_ext - raw_sk_7` to `u_ext - raw_sk_7.keys()` (`enumerate_raw_sk_catalog` returns a `dict`).
- **Pre-freeze unit, pilot, & determinism checks:**
  - `SparseBucketPairScheduler` randomized eviction check: `214` unique active pairs, `0` dead/duplicate pairs.
  - All 5 bounded policies at `k_cap = 50`, `60k` allocs: `verify_tombstone_bfs() == True` every window, `len(seen) <= 52`, `eval + canon + compile == exec`, `static_small` `0` evictions, `backbone` exact `live_children`.
  - Excluded pilot seed `32001` at full `1.8M`: `EXEC` `5.20 s` (`U_hard = 36`), `R3` (`1,136`) & `R4` (`311`) exact histogram match, `s10_full` util `0.3444`, `s11_full` `0.3217`, `bank_full` `0.8571`, `LIT s10_full` `0.3258`, `BOUNDED_BACKBONE` `5.22 s` (`tombstone_bfs == True`).
  - Dual `--scale 0.03` smoke runs (`16.70 s`, `16.20 s`) + `python -m fkc032.verify --replay --allow-dirty`: **EXACT MATCH**.
- **Confirmatory run & strict verifier (`without --allow-dirty`):**
  - `python -m fkc032.run <scratch_out> --package fkc032/results` — exit `0`, `432.53 s`.
  - `python -m fkc032.verify` — `FKC-032 VERIFY OK | U_hard=350 (complements 350/116/61/67) | T2=0viol | EXEC0 DAG=106 (va=1508) | LIT0 DAG=102 (va=1469) | strict_budgets=OK | tombstone_bfs=OK | provenance=CLEAN_EXACT | summary.json 100% exact match`.
- **Prior-phase regressions (all exit `0`):**
  - `python -m fkc031.verify` — `FKC-031 VERIFY OK` (all 11 frozen verdicts intact)
  - `python -m fkc030.verify` — `FKC-030 VERIFY OK` (all 12 frozen verdicts intact)
  - `python -m fkc029.verify` — `FKC-029 VERIFY OK` (all 8 frozen verdicts intact)
  - `python -m fkc028.verify` — `Primitive scope: 523`, `60/60` balanced certified
  - `python -m pytest fkc002 -q` — `18 passed in 6.72s`
- **Independent blind review (`fkc032-blind-review`, closed):** **PASS_WITH_DISCLOSURES** (`0` P0, `0` P1, `6` P2, `10` P3). See `REVIEW_RECORD.md`.

## Pending external preservation actions (awaiting explicit user confirmation)

- Stage and commit untracked `fkc032/results/` and documentation (`RESULTS.md`, `EXECUTION_STATE.md`, `RESUME_HANDOFF.md`, `REVIEW_RECORD.md`) on `research/protomind-fkc-032-functional-organization`.
- Push `research/protomind-fkc-032-functional-organization` to GitHub (`origin`).
- Back up FKC-032 archive to Google Drive mirror (`G:\내 드라이브\ProtoMind-Archive\protomind_fkc_032_<shortsha>`) and upload checksum manifest via Google Drive API.
