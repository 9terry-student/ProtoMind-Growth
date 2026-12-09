# FKC-039 Execution State & Cost Ledger

* **Phase:** FKC-039 — Continued Endogenous Knowledge Expansion (`protomind_core` v1.3.0)
* **Status:** **COMPLETE** (final commit, push, Drive mirror, and API checksum upload executed immediately upon committing these docs)
* **Branch:** `research/protomind-fkc-039-continued-endogenous`
* **Compute Mode:** `CPU_ONLY_ZERO_GRADIENT` (zero GPU usage, zero gradient updates)
* **Python / OS:** Python `3.13.2` on `Windows-11-10.0.26300-SP0`

## Commit Lineage

| Milestone | Commit SHA | Notes |
|---|---|---|
| Parent FKC-036 final | `a6c08666b40d57b974149c9fc6357300bc20cb90` | Frozen & preserved (`run.zip` `e4c76e6b…a54d`) |
| Parent FKC-037 final | `16fb0ac0e3844e498e6f6345498c3d0fe6e8fd78` | Frozen & preserved (`run.zip` `aef5fcd4…ae2c`) |
| Parent FKC-038 final | `3235e7079b00d3d09bc07f1f13456dfc8ab0447f` | Frozen & preserved (`run.zip` `980e58bf…efd8`; `H3a = NOT_SUPPORTED` permanently frozen) |
| FKC-039 prospective registration | `57d98c2c3f7279a177ae740ac6f231592ed03aa7` | Locked `fkc039/registry/E1..E4*.json` + `REGISTRATION_SHA256SUMS` + `AGENTS.md` (7 files, `+503`) |
| FKC-039 frozen code (attempt 1) | `f26af9c41b172eb906528ec9c2eb647c69166e77` | `protomind_core` v1.3.0 + `fkc039/{__init__,run,verify}.py` (7 files, `+5,767 / -86`); full run cancelled at `3,355 s` |
| FKC-039 re-frozen code (official) | `826c0bff27aea7bc0b456d1137162bf0dac13636` | Exact reverse-dep max-heap `lossless_backward_subsumption` + E4 per-seed print logging (2 files, `+70 / -15`) |
| FKC-039 final preservation | *(HEAD commit adding results + docs)* | `fkc039/results/{run.zip,summary.json,SHA256SUMS}` + 4 official markdown records |

## Stage Status & Measured Wall-Clock Ledger (Includes Failed/Cancelled Runs)

| Stage | Status | Wall Time | Outcome / Notes |
|---|---|---:|---|
| Excluded pilot & design (`seed 38993`; `39007` unused) | COMPLETED | — | Kept strictly outside `repo/`; verified `0` occurrences as seed keys/values in `run.zip` |
| Prospective registration lock (`57d98c2`) | COMPLETED | — | 4 study JSONs + `REGISTRATION_SHA256SUMS` locked prior to implementation |
| Initial code freeze (`f26af9c`) + `--scale 0.08` smoke | COMPLETED | — | Produced baseline `smoke_run.zip` in scratch |
| **Confirmatory attempt 1 (`f26af9c`, `--scale 1.0`)** | **CANCELLED (exit 137)** | **3,355.0 s** (`55m 55s`) | Stalled in E4 due to `O(M^3)` `lossless_backward_subsumption`. E1–E3 summaries printed before cancellation; partial outputs treated as exploratory only and **not** archived |
| Pilot bottleneck profiling (`seed 38993`, `profile_e4_38993.py`) | COMPLETED | 57.5 s (post-opt; prior hit 90 s cap) | `K2@P32` prune `46.14 s → 1.03 s` (`44.7×`); `ps.update@P48` prune `9.42 s → 0.08 s` (`112.9×`) |
| Subsumption equivalence test (`test_subsumption_equiv.py`) | COMPLETED | — | Fixed `n == 0` identity guard (`n <= 1 → n == 0`); `500` random/edge trials + `2` real P16 hooks: `0` mismatches |
| Post-opt smoke (`--scale 0.08`) & diff vs `smoke_run.zip` | COMPLETED (exit 0) | — | `e1`, `e2`, `e3`, `verdicts` byte-identical; `e4` differed only by `0.01 KB` in `checkpoint_sizes_kb`; `fkc039.verify` `PASS (0 errors)` |
| **Official confirmatory attempt 2 (`826c0bf`, `--scale 1.0`)** | **COMPLETED (exit 0)** | **2,398.03 s** (`39m 58s`) | `dirty = false`; `E1 34.57 s`, `E2 218.65 s`, `E3 211.30 s`, `E4 1,930.61 s`; **`10 SUPPORTED / 1 NOT_SUPPORTED` (`H2b`)** |
| **Standalone `fkc039.verify --archive fkc039/results/run.zip`** | **COMPLETED (exit 0)** | **221.7 s** | **`PASS (0 errors)`**, `11/11` verdicts & `3/3` live checkpoint parity exact |
| Historical regressions (`run_regressions_039.py` + `fkc036` direct) | COMPLETED | ~195 s | `fkc038@3235e70` `PASS` (`75.14 s`), `fkc037@16fb0ac` `PASS` (`28.39 s`), `fkc036@a6c0866` `PASS CLEAN_EXACT` (initial `--pkg` flag gave `rc = 2`, rerun with positional dir), `fkc034..028` `7/7` `rc = 0`, `pytest fkc002` `18 passed` (`7.06 s`); `fkc038@live` expected `TypeError` (`_law_cache` removed); `fkc035@live` pre-existing `E3c = 2` |
| Independent blind review (`fkc039-blind-review`, `task_agent_mxfqu8xu_e`) | **COMPLETED** | — | **`PASS_WITH_DISCLOSURES`** (`0 CRIT / 0 MAJ / 5 MIN / 10 DISC`), `90/90` checks & `11/11` verdicts exact |

## Confirmatory Attempt 2 Allocation & Verifier-Op Accounting

* **E2:** `2 arms × 7 seeds × ~1.2M exec_allocs` = **`16,787,592`** `exec_allocs`. Cumulative verifier `db_ops` (`7`-seed sums): `SURV` (`FULL 10,097,300`, `PERS 7,222,296`, `NAIVE 6,230,041`); `UNIF` (`FULL 11,125,529`, `PERS 8,811,444`, `NAIVE 8,436,131`) — total **`51,912,741`** `db_ops` (measured `sk_eval_allocs = 0`).
* **E3a:** Reuses E2 P16 states (`sk_eval_allocs = 0`). `K2` verifier `db_ops` sum across 14 arm-seeds = **`10,284,236`**.
* **E3b:** `4 arms × 7 seeds × ~1.2M total_allocs` = **`33,574,466`** `total_allocs` (`33,005,658` `exec_allocs` + `568,808` `BATCH` `theory_allocs`; `FULL`/`INCR` `theory_allocs = 0`).
* **E4:** `4 arms × 7 seeds × ~4.8M exec_allocs` = **`134,380,459`** `exec_allocs` + `3` uninterrupted 64-period parity reruns (`~14.4M` `exec_allocs`, estimated from `3 × 4.8M`). Persistent endogenous trajectory verifier `db_ops` sum = **`33,172,346`** (plus `P32`/`P64` `K2` `db_ops`, e.g. `20.86M` on `FIXED36` `seed = 39019` P64 alone; `sk_eval_allocs = 0`).
* **Total official confirmatory SK engine allocations:** **`~199.1M`** (measured `184,742,517` + `~14.4M` parity reruns; **CPU-only, zero GPU, zero gradients**). Note: attempt 1 (`3,355 s`, cancelled) consumed additional unarchived CPU time prior to E4 completion.

## Authoritative File SHA-256 Registry

* `fkc039/registry/E1_CORE_V1_3_INTEGRITY_AND_REAUDIT.json`: `946210601f79572a09375be845866f7107a64dd15ddfda2ca204d11751ce030e`
* `fkc039/registry/E2_CONTINUOUS_INCREMENTAL_ENDOGENOUS.json`: `72de985ccb6c8ce95b9ed2cd86741225562614bb3dfe0572708dd5bf9a758b4a`
* `fkc039/registry/E3_KNOWLEDGE_FROM_KNOWLEDGE_AND_ONLINE.json`: `fac83d6280a7e5c5776532efbf600d4558f31cfe9acfb1ff952bfe8dfb9d88fd`
* `fkc039/registry/E4_EXTENDED_64P_EXPANSION.json`: `de33c03d6f9ec9b8b97f30e7df37d32f0df543612564ca24d3c7bdcab741ca39`
* `protomind_core/__init__.py`: `425f67299c6688d362206b7d3b229f49dfb33542d6884446c8e22eb74a95b175`
* `protomind_core/__main__.py`: `29303a44e30aca8bc8c384d57988b8aa35f4ac7876bd2f687473f06ed50792f4`
* `protomind_core/sk_engine.py`: `4782b82659c4c1f8551653f32489efcb2eba54ec311ce3a301355d5c1274deb0` (unchanged from FKC-038)
* `protomind_core/verifier.py`: `6d493e7d54850eb7b9b7b9e15b115af69546e0767daa6788863a9220973e26f1`
* `protomind_core/core.py`: `b6d5bc22f1c28a533dd891b95437ed78485d66bec13191315de268d8bfd5cf4a`
* `fkc039/__init__.py`: `ebddbd4ff7ebb5fee26f948b003fc9fd84e5e6d8bb512efedd709669bf1aa29d`
* `fkc039/run.py`: `f904a5b76c719ad300dd367cb532547fc4fbdcdc37c84b871e12b0ea56462898`
* `fkc039/verify.py`: `748ccd195e4f9e824bdf230e70bc9e1f95045ce40e965d3ce5705d2acbc2393e`
* `fkc039/results/run.zip` (`12,442,419 B`): `10a3a23d5e4f9e824bdf230e70bc9e1f95045ce40e965d3ce5705d2acbc2393e`
* `fkc039/results/summary.json` (`8,286 B`): `c69dd01fd28e793eae95914370dab03eea4e98a4d23352c4aded09771ca3b052`
* Parent `fkc038/results/run.zip` (read-only): `980e58bf43f37f60717a3a1e0b1752a2bf75b62c280001ea058770bcf634efd8`
* Parent `fkc037/results/run.zip` (read-only): `aef5fcd4fa7fc2ad95e2e583de836379b4a440bc23df09bf4eb0cad6ce53ae2c`
* Parent `fkc036/results/run.zip` (read-only): `e4c76e6bbc584139d140b7e036cc41b305b426fc46356b6ad81023a29749a54d`
