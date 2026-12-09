# FKC-041 Execution State & Cost Ledger

* **Phase:** FKC-041 — Development Across Acquired Forms of Knowledge (`protomind_core` v1.5.0)
* **Status:** **COMPLETE** (final docs commit, push to `origin`, local Drive mirror with git bundle, and Drive API checksum upload executed immediately under standing §9 authorization)
* **Branch:** `research/protomind-fkc-041-cross-form-knowledge-dev`
* **Compute Mode:** `CPU_ONLY_ZERO_GRADIENT` (zero GPU usage, zero gradient updates)
* **Python / OS:** Python `3.13.2` on `Windows-11-10.0.26300-SP0`

## Commit Lineage

| Milestone | Commit SHA | Timestamp / Notes |
|---|---|---|
| Parent FKC-036 final | `a6c08666b40d57b974149c9fc6357300bc20cb90` | Frozen & preserved (`run.zip` `e4c76e6b…a54d`, `3/6 SUPPORTED`) |
| Parent FKC-037 final | `16fb0ac0e3844e498e6f6345498c3d0fe6e8fd78` | Frozen & preserved (`run.zip` `aef5fcd4…ae2c`, `5/8 SUPPORTED`) |
| Parent FKC-038 final | `3235e7079b00d3d09bc07f1f13456dfc8ab0447f` | Frozen & preserved (`run.zip` `980e58bf…efd8`, `7/10 SUPPORTED`; `H3a = NOT_SUPPORTED` frozen) |
| Cancelled FKC-039 Attempt 1 | `f26af9c41b172eb906528ec9c2eb647c69166e77` | Preserved by reference (cancelled in E4 after `3,355 s`; no archived telemetry in `repo/`) |
| Parent FKC-039 final | `71c6ab8c4d5b24e4a03b311f8516f7404d9fabda` | Frozen & preserved (`run.zip` `10a3a23d…393e`, `10/11 SUPPORTED`; `H2b = NOT_SUPPORTED` frozen) |
| Parent FKC-040 final | `f92be29b79b7196d36310511766d89d72fb6d6da` | Frozen & preserved (`run.zip` `0dc41e00…28c2`, frozen run `b107d48e…`, `9/11 SUPPORTED`: `H3b` inconclusive, `H4c` null; post-run `verify.py` fix `79f9d6a2…`) |
| FKC-041 prospective registration lock | `39153bff54a771480884af682dc6bfc8feae9989` | `2026-12-09T18:24:00+09:00` — locked `fkc041/registry/E1..E4*.json` + `REGISTRATION_SHA256SUMS` + `AGENTS.md` (**0 amendments**) |
| FKC-041 frozen code (official run) | `6394119a3961e1e5d4485d8c6daa52abcedbad80` | `2026-12-09T18:43:52+09:00` — `protomind_core` v1.5.0 + `fkc041/{__init__,run,verify}.py` (`6` files, `+4,575 / -107`; untouched post-run) |
| FKC-041 final preservation | *(HEAD commit)* | Adds `fkc041/results/{run.zip,summary.json,SHA256SUMS}` + 4 official markdown records (`RESULTS.md`, `EXECUTION_STATE.md`, `REVIEW_RECORD.md`, `RESUME_HANDOFF.md`) only |

## Stage Status & Measured Wall-Clock Ledger (Includes Failed/Debugged Runs)

| Stage | Status | Wall Time | Outcome / Notes |
|---|---|---:|---|
| Excluded pilot diagnostics (`seed 41011`) | COMPLETED | — | Scratch-only (`pilot_fkc041*.py`, `check_uc_41011.py`, plus full-scale `gl_reduce` check `10.6 s`: `288/288` elig, `71/71 PROVED`); excluded from confirmatory runs |
| Prospective registration lock (`39153bf`) | COMPLETED | — | `4` registry JSONs + `REGISTRATION_SHA256SUMS` + `AGENTS.md` locked pre-code; `0` pre- or post-run amendments (`m40-2` fixed) |
| Pre-freeze smoke debugging (`--scale 0.08`) | COMPLETED | ~`200 s` total | Fixed battery schema, `VerifyCache` call target (`verify_rewrite_trace`), `verify_open_equiv_db` `cache=` removal, `syn_dag` node/str-key format, list assertions on `verify_sk_dag_nodes`, `core.checkpoint()`/`from_checkpoint()`, `_DualEvalProbe` nesting depth (for `sk_engine.py:360` recursion), law-dict format in `verify_rewrite_trace`, and `_pat_str` canonical key in `verify.py`. Failed intermediate smoke attempts before fix exited `1` at `E1`/`E2` (3 short runs ~4–8 s each) and 1 full smoke (`56.5 s`, `verify.py` caught 27 `_pat_str` replay mismatches) |
| Pre-freeze clean smoke + determinism + strict verifier | COMPLETED | `56.8 s` + `56.9 s` + `6.46 s` | Both smoke runs `8/12 SUPPORTED`; clock-stripped JSON diff `DET_DIFFS: []` across all 6 members; strict `fkc041/verify.py` (no `--allow-code-drift`) `PASS (0 errors, code_drifted=[])`. Temporary `smoke_run.zip` / `smoke_summary.json` removed after confirmatory run |
| **Official confirmatory run (`6394119`, `--scale 1.0`)** | **COMPLETED (exit 0)** | **1,781.08 s** | `code_or_registry_dirty = false`; `E1 13.90 s`, `E2 345.72 s`, `E3 440.96 s`, `E4 980.19 s`; archived `10/12 SUPPORTED` (`9/12` strict registered text per `MAJ-1`) |
| **Strict frozen `fkc041/verify.py` (`e3e6e257…`, no drift flag)** | **COMPLETED (exit 0)** | **33.96 s** | **`PASS (0 errors, code_drifted=[])`** on first attempt (`m40-1` fixed); `13,484` unique laws at `500k`, `286` entailed traces, `511` Birkhoff countermodels, `102` conditional Horn certs, `16,182` E4 explanation traces, `532` online traces, `replay_direct_eval_calls = 0` (`replay 27.33 s`) |
| Detached historical snapshot verification (`verify_hist_fkc041.py`) | PARTIAL (attempt 1) → **PASS** | `174 s` + `32.31 s` | Initial wrapper run: `fkc039@71c6ab8` `PASS` (`149.71 s` wrapper / `143.8 s` verify, `--skip-live-e4-ckpt`, `10/11`), `fkc038@3235e70` `PASS` (`72.49 s`, `7/10`), `fkc037@16fb0ac` `PASS` (`29.47 s`, `5/8`), `fkc036@a6c0866` `PASS` (`32.24 s`, `3/6`); `fkc040@f92be29` failed (`34.44 s`) solely due to Windows `git archive` CRLF conversion changing LF hashes (`0` logic/replay errors). Re-extracted `fkc040@f92be29` with `-c core.autocrlf=false`: **`PASS` (`32.31 s`, `errors=[]`, `code_drifted=['fkc040/verify.py']`, `9/11`)**. All `5/5` live repo `run.zip` SHA-256 hashes matched pinned values |
| Independent blind review (`blind-review-fkc041`, `task_agent_mxfzd1ta_g`) | **COMPLETED** | — | **`PASS_WITH_DISCLOSURES`** (`0 CRIT / 1 MAJ / 7 MIN`); strict `verify.py` independently re-run (`34.9 s`, `0` errors); `repo/` confirmed unmodified (see `fkc041/REVIEW_RECORD.md`) |

## Confirmatory Allocation & Verifier-Op Accounting

* **Allocation-Cap Boundary (`m40-9` / `MAJ-1`):** `accounting_boundary` separates rollout-capped `exec_allocs` (`75,000 allocs/period`) from uncapped logged `theory_allocs`, `endo_verifier_db_ops`, and `verify_dag_db_ops`. Present on `ProtoMindCore.cost_ledger`, `PersistentEndoState.update`, `expand_equational_knowledge`, and `discover_scoped_knowledge`; **omitted** on `extract_endogenous_knowledge` (`core.py:4098`), `derive_knowledge_from_knowledge` (`core.py:4484`), and `discover_laws` (`core.py:5731`) — disclosed as `MAJ-1`.
* **E1 (`13.895 s`):** Positive control `20` top-level `eval_demand` calls; `0` across all `5` endogenous zero-eval paths; `discover_laws` (`ground_sub_samples = 6`) logged `1,170 == 1,170` top-level `eval_demand` delta (`128 PROVED / 0 REFUTED / 40 UNRESOLVED` ground-sub samples).
* **E2 (`345.721 s`):** `2 policies × 7 seeds × 20 periods × 75,000 allocs/period` nominal rollout budget (`~21.0M` `exec_allocs`, shared across arms, plus `7` `survival` `P12 -> P20` round-trip continuations). Cumulative verifier `db_ops` = **`32,615,810`** (incl. `898,771` tool-DAG `db_ops`; `direct_eval_demand_calls = 0`):
  * `survival`: `FULL_REBUILD 7,355,010`, `PERS_V1_HIST 3,401,506`, `PERS_V2_COMPACT 3,401,506`, `PERS_V2_ACTIVE_ONLY 3,320,105`, `PERS_V2_PRUNE_SUP1 3,412,540`.
  * `uniform`: `FULL_REBUILD 5,172,138`, `PERS_V1_HIST 2,200,172`, `PERS_V2_COMPACT 2,200,172`, `PERS_V2_ACTIVE_ONLY 2,152,661`.
* **E3 (`440.958 s`):** Reuses E2 `P16` snapshots (`direct_eval_demand_calls = 0`).
  * `expand_equational_knowledge` verifier `db_ops` = **`49,726,308`** (incl. `190,076` tool-DAG `db_ops`): `survival` (`LAW_ONLY_ITER 9,476,957`, `UNIFIED_GL_REDUCE 11,666,680`, `UNIFIED_GL_BOTH 8,491,381`, `UNIFIED_FULL 12,798,783`) + `uniform` (`950,652`, `1,138,832`, `3,178,564`, `2,024,459`).
  * `discover_scoped_knowledge` verifier `db_ops` = **`624,064,477`** (incl. `47,519` tool-DAG `db_ops`; dominated by ~`6.2k–6.7k` formal equivalence checks per run across `14` runs).
* **E4 (`980.190 s`):** Prospective continuation `P17–P24` + `16,182` bounded explanation traces (`P16 -> P24` and `P16` LOO), plus `7` `survival` online fallback runs (`P1–P12`): measured `exec_allocs` = **`6,293,345`** (`898,808–899,490`/seed), `endo_verifier_db_ops` = **`2,891,165`**, `verify_dag_db_ops` = **`82,487`** (`refresh_direct_eval_calls = 0`).
* **Total measured verifier `db_ops` (E2 + E3 + E4 online):** **`709,380,247`** (`CPU-only, zero GPU, zero gradients`).

## Authoritative File SHA-256 Registry

* `fkc041/registry/E1_CORE_V1_5_INTEGRITY_AND_REMEDIATIONS.json`: `d54f45617edf4a6fdb9822fc8089c90a1b9de775bc4e07f7c447c9c1a5e013da` (unchanged from `39153bf`)
* `fkc041/registry/E2_PERSISTENT_SUPPORT_PARITY_AND_LIFECYCLE.json`: `fb4fe23f50fefbc53ca9b7e44abf62276f35af3c7ae8ee376e9e29ea40d47cfe` (unchanged from `39153bf`)
* `fkc041/registry/E3_CROSS_FORM_EXPANSION_AND_SCOPED_KNOWLEDGE.json`: `d99721f86f92627060ab39aefcfb29153b1d87768f88963288b11e9787c292f9` (unchanged from `39153bf`)
* `fkc041/registry/E4_PROSPECTIVE_DEVELOPMENT_AND_LOO_AUDIT.json`: `53f15cf95c36fdf8b99be42e149eebfdbe9cf129d2f036da7fc275751c54ab2a` (unchanged from `39153bf`)
* `fkc041/registry/REGISTRATION_SHA256SUMS`: `b6bf97f2024d176dadfd8cd30b77b2388ae985401feef6ae8d782cf76ccbffa8` (unchanged from `39153bf`)
* `protomind_core/__init__.py`: `b4d9108b2156d450cce13b0c316e6d6e7e49bc0b27a2eb3a88ce79a56d45ccd6`
* `protomind_core/__main__.py`: `f9894ef12aa98d65240d9576178cff4a1eebbd11092c3341b69000bbdc6658b2`
* `protomind_core/sk_engine.py`: `4782b82659c4c1f8551653f32489efcb2eba54ec311ce3a301355d5c1274deb0` (unchanged since FKC-038)
* `protomind_core/verifier.py`: `362b75c360e7d160cb5b49df0906c78716cb42996d611698800d638b331af767` (unchanged from FKC-040)
* `protomind_core/core.py`: `aa52a14796a639e4ef0b3647aaeb2da5594a6ac2a17218633fe632d324d2584c`
* `fkc041/__init__.py`: `9354996ab58a1e26f0aa578bd68f14afabe539191fd27f9a98e3ac8ec737e001`
* `fkc041/run.py`: `d837076c23e286db37a9c0dcce7f4c5c1c8dbe2d2515dac34ed2691786fa6124`
* `fkc041/verify.py`: `e3e6e257bea59b12852dbcfcb9e3a337568d56b70879ba05cb09821ce8b16409`
* `fkc041/results/run.zip` (`3,380,256 B`): `b560817ec1f06777f07bbd23a6d1118859a05723f2aad49b371fc472e088a363`
* `fkc041/results/summary.json` (`12,333 B`): `7b8440b0ab561c4513aff60d81bd645693f64b88de1d1a283db1d2c3c37e6c9b`
* Historical read-only archives (unchanged, verified live SHA-256 match): `fkc040` `0dc41e00504a9aa8ee25c54abc6a3e3ec0528f929b8f0888fa34004a779328c2`, `fkc039` `10a3a23d5e4f9e824bdf230e70bc9e1f95045ce40e965d3ce5705d2acbc2393e`, `fkc038` `980e58bf43f37f60717a3a1e0b1752a2bf75b62c280001ea058770bcf634efd8`, `fkc037` `aef5fcd4fa7fc2ad95e2e583de836379b4a440bc23df09bf4eb0cad6ce53ae2c`, `fkc036` `e4c76e6bbc584139d140b7e036cc41b305b426fc46356b6ad81023a29749a54d`
