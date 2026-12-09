# FKC-040 Execution State & Cost Ledger

* **Phase:** FKC-040 — Continued Development of Acquired Knowledge (`protomind_core` v1.4.0)
* **Status:** **COMPLETE** (final commit, push, Drive mirror, and API checksum upload executed immediately upon committing these docs)
* **Branch:** `research/protomind-fkc-040-acquired-knowledge-dev`
* **Compute Mode:** `CPU_ONLY_ZERO_GRADIENT` (zero GPU usage, zero gradient updates)
* **Python / OS:** Python `3.13.2` on `Windows-11-10.0.26300-SP0`

## Commit Lineage

| Milestone | Commit SHA | Notes |
|---|---|---|
| Parent FKC-036 final | `a6c08666b40d57b974149c9fc6357300bc20cb90` | Frozen & preserved (`run.zip` `e4c76e6b…a54d`) |
| Parent FKC-037 final | `16fb0ac0e3844e498e6f6345498c3d0fe6e8fd78` | Frozen & preserved (`run.zip` `aef5fcd4…ae2c`) |
| Parent FKC-038 final | `3235e7079b00d3d09bc07f1f13456dfc8ab0447f` | Frozen & preserved (`run.zip` `980e58bf…efd8`; `H3a = NOT_SUPPORTED` frozen) |
| Cancelled FKC-039 Attempt 1 | `f26af9c41b172eb906528ec9c2eb647c69166e77` | Preserved by reference (cancelled in E4 after `3,355 s`; no archived telemetry in `repo/`) |
| Parent FKC-039 final | `71c6ab8c4d5b24e4a03b311f8516f7404d9fabda` | Frozen & preserved (`run.zip` `10a3a23d…393e`; `10/11 SUPPORTED`, `H2b = NOT_SUPPORTED` frozen) |
| FKC-040 initial registration lock | `38537fc94ba6eeffe13a3172b4acdbae17410691` | Locked `fkc040/registry/E1..E4*.json` + `REGISTRATION_SHA256SUMS` + `AGENTS.md` (6 files, `+379`) |
| FKC-040 frozen code (official run) | `b107d48e817f111efa6c597729241940ddd525a7` | `protomind_core` v1.4.0 + `fkc040/{__init__,run,verify}.py` + pre-exec E2/E4 `rollout_config.limits` update to `sk_engine.DEFAULT_LIMITS` (`max_steps 4000→400`, `max_allocs 8000→1200`, dropped `max_depth`, added `max_visits/max_arity/max_lambda_depth/max_canon_tree`; see `m40-2`) |
| FKC-040 final preservation | *(HEAD commit)* | Post-run `fkc040/verify.py:905-910` replay fix (`m40-1`) + `fkc040/results/{run.zip,summary.json,SHA256SUMS}` + 4 official markdown records |

## Stage Status & Measured Wall-Clock Ledger (Includes Failed/Post-Run Checks)

| Stage | Status | Wall Time | Outcome / Notes |
|---|---|---:|---|
| Excluded pilot diagnostics (`seed 40009`) | COMPLETED | — | Kept strictly outside `repo/` (scratch scripts `diag_fkc040*.py`); excluded from confirmatory runs |
| Initial prospective registration lock (`38537fc`) | COMPLETED | — | 4 study JSONs + `REGISTRATION_SHA256SUMS` locked pre-implementation |
| Pre-exec `E2`/`E4` limits amendment + code freeze (`b107d48`) | COMPLETED | — | `E2` `47931cfc… → 6d9b2f03…`, `E4` `f85d6139… → f567614b…`; `E1`/`E3` unchanged; zero hypotheses/seeds/criteria altered (`m40-2`) |
| Smoke tests & determinism check (`--scale 0.08`) | COMPLETED | — | Fixed `_apply_sub` shift in `refutation_spec`, `from_dict` leaf `rep_size`, `verify_sk_dag_nodes` call counter, E1 battery (`32/32`), deep left-spine direction prior to freeze |
| **Official confirmatory run (`b107d48`, `--scale 1.0`)** | **COMPLETED (exit 0)** | **788.53 s** | `code_or_registry_dirty = false`; `E1 4.72 s`, `E2 367.35 s`, `E3 114.13 s`, `E4 291.16 s`; **`9 SUPPORTED / 2 NOT_SUPPORTED`** (`H3b` inconclusive per `M40-1`, `H4c` null) |
| Frozen `fkc040.verify` (`e603f890…`, strict mode) | **FAILED (exit 1)** | **37.34 s** | `1` error: `"replay E2 state_json_bytes mismatch at P20"` (`verify_direct_mult_all=False` at P20; `m40-1`). All artifact checks passed (`0` other errors) |
| Post-run amended `fkc040.verify` (`79f9d6a2…`, `--allow-code-drift`) | **COMPLETED (exit 0)** | **38.46 s** | **`PASS (0 errors)`**, `code_drifted = ["fkc040/verify.py"]`, live replay `seed 40013` `24.7 s` (`direct_eval_calls = 0`), `11/11` verdicts exact |
| Detached historical snapshot verifiers (`git archive`) | COMPLETED | — | `fkc039@71c6ab8` `PASS` (`169.2 s` verify / `174.7 s` wrapper, `--skip-live-e4-ckpt`, `10/11`), `fkc038@3235e70` `PASS` (`7/10`), `fkc037@16fb0ac` `PASS`, `fkc036@a6c0866` `PASS` (`38.9 s`, `3/6`) |
| Independent blind review (`blind-review-fkc040`, `task_agent_mxfvyhgy_f`) | **COMPLETED** | — | **`PASS_WITH_DISCLOSURES`** (`0 CRIT / 2 MAJ / 11 MIN`), `11/11` verdicts exact (see `fkc040/REVIEW_RECORD.md`) |

## Confirmatory Allocation & Verifier-Op Accounting

* **Allocation-Cap Boundary Disclosure (`m40-9`):** Endogenous verifier `db_ops` (both `endo_verifier_db_ops` and `verify_dag_db_ops`) are logged separately in `cost_ledger` and are **not** charged against the rollout `exec_allocs` cap (`75,000 allocs/period`).
* **E1:** Probe run (`4.72 s`); positive control `1,766` `eval_demand` calls; `discover_laws` `5,712` `theory_allocs` (`+420` `unique_eval_calls`, `ground_sub_samples = 0`; see `m40-6`).
* **E2:** `2 policies × 7 seeds × 20 periods × 75,000 allocs/period` nominal rollout budget (`~21.0M` `exec_allocs`, exact rollout counter not stored in `e2.json`; each policy-seed rollout shared across arms, plus `7` P12→P20 compact round-trip continuations). Cumulative verifier `db_ops`: `survival` **`29,289,249`** (`FULL 9,357,753`, `V1 5,023,874`, `V2 5,023,874`, `ACTIVE_ONLY 4,892,953`, `PRUNE_STALE_SUP1 4,990,795`) + `uniform` **`9,148,619`** (`FULL 4,160,905`, `V2 2,549,642`, `ACTIVE_ONLY 2,438,072`) = **`38,437,868`** total `db_ops` (incl. `773,184` tool-DAG `db_ops`; `direct_eval_demand_calls_total = 0`).
* **E3:** Reuses E2 P16 states (`direct_eval_demand_calls_total = 0`). Cumulative verifier `db_ops`: `survival` `9,169,950` (`UNIFIED 6,061,125` + `LAW_ONLY 3,108,825`; tool-DAG `47,520`) + `uniform` `2,430,474` (`UNIFIED 1,654,508` + `LAW_ONLY 775,966`; tool-DAG `41,964`) = **`11,600,424`** total `db_ops` (incl. `89,484` tool-DAG `db_ops`).
* **E4:** `4 arms × 7 seeds × 16 periods`: measured **`33,579,268`** `exec_allocs` (`BASE 8,394,457`, `INCR_T2_SHORTCUT 8,394,309`, `UNIFIED_SHORTCUT 8,395,768`, `UNIFIED_REWRITE_EXEC 8,394,734`), `theory_allocs = 0`. Verifier `endo_verifier_db_ops` = **`39,898,941`** (`BASE 0`, `INCR_T2 1,955,525`, `UNIFIED_SC 18,634,448`, `UNIFIED_RW 19,308,968`) + `verify_dag_db_ops` = **`328,901`** (`84,271 + 80,544 + 80,600 + 83,486`).
* **Total measured verifier `db_ops` (E2 + E3 + E4):** **`90,266,134`** (`CPU-only, zero GPU, zero gradients`).

## Authoritative File SHA-256 Registry

* `fkc040/registry/E1_CORE_V1_4_INTEGRITY_AND_ACCOUNTING.json`: `251ad5603b1187d6b476202fdd4a99bfd605a3a949ca399fe62144ca0d0e6b06` (unchanged from `38537fc`)
* `fkc040/registry/E2_PERSISTENT_COMPACTION_AND_LIFECYCLE.json`: `6d9b2f03b3c1f6083adc4374e9b6dbe30e077627558e531a52484b27886fd844` (initial `38537fc`: `47931cfc3134be01a4cceecced925f35c4afa0e6072448b1b4537b02e6d71a6e`)
* `fkc040/registry/E3_UNIFIED_EQUATIONAL_EXPANSION_AND_EXPLANATION.json`: `3496a5c6a53d40cedcdaf6bbc46d3f763df4a46936cbea0ca485a0dc1d2650ff` (unchanged from `38537fc`)
* `fkc040/registry/E4_ONLINE_UNIFIED_UTILIZATION.json`: `f567614bdefaa59a8b3ac87c5e011c07943f5ec5ec263269d79fc1ddfd736865` (initial `38537fc`: `f85d6139aaea4cc46daaee4ae9e3fec04b07aa9f4f2e0635e173657c9ebdd6f5`)
* `protomind_core/__init__.py`: `ff5ec62407dca435a776fa92bbcd383af02078846014373993c68d2c0fe8f1ac`
* `protomind_core/__main__.py`: `8416862568c940773464ad9941e0353d89536efe6fb0581602f6a2812c5107f0`
* `protomind_core/sk_engine.py`: `4782b82659c4c1f8551653f32489efcb2eba54ec311ce3a301355d5c1274deb0` (unchanged from FKC-038/039)
* `protomind_core/verifier.py`: `362b75c360e7d160cb5b49df0906c78716cb42996d611698800d638b331af767`
* `protomind_core/core.py`: `70ac5d956faef3149885cb236fb2d4812114d3372a0029479511bcddee655ebe`
* `fkc040/__init__.py`: `94ac3c448e5a1a4d5577972355a39d006d0a8d22dcda1894891f505074b85461`
* `fkc040/run.py`: `9e0e40e7092a2bd1abd567aeaf95e18eadcfa2fd5d479941979be66fad3d3a35`
* `fkc040/verify.py` *(frozen `b107d48`)*: `e603f890feb12b8614e14e5405596608b6cbd0a3798723f5ae21c52311e35bf0`
* `fkc040/verify.py` *(post-run replay fix, `HEAD`)*: `79f9d6a2b9381f653d224b5d2fa5c1d10a671a6d51b58eea942d0794797024dc`
* `fkc040/results/run.zip` (`962,263 B`): `0dc41e00504a9aa8ee25c54abc6a3e3ec0528f929b8f0888fa34004a779328c2`
* `fkc040/results/summary.json` (`3,128 B`): `71169641dc5d2937d5bcc4174c44e0b0d53252985eebbaa502437ae4e72fb95f`
* Historical read-only archives (unchanged): `fkc039` `10a3a23d5e4f9e824bdf230e70bc9e1f95045ce40e965d3ce5705d2acbc2393e`, `fkc038` `980e58bf43f37f60717a3a1e0b1752a2bf75b62c280001ea058770bcf634efd8`, `fkc037` `aef5fcd4fa7fc2ad95e2e583de836379b4a440bc23df09bf4eb0cad6ce53ae2c`, `fkc036` `e4c76e6bbc584139d140b7e036cc41b305b426fc46356b6ad81023a29749a54d`
