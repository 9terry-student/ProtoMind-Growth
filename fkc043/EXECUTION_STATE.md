# FKC-043 Execution State & Cost Ledger

- **Phase:** `FKC-043` — Autonomous Knowledge Revision and Sustainable Knowledge Development (`protomind_core` **v1.7.0**)
- **Branch:** `research/protomind-fkc-043-autonomous-knowledge-rev`
- **Status:** **CONFIRMATORY RUN, STRICT VERIFY, HISTORICAL REGRESSIONS, BLIND REVIEW & DOCS COMPLETE** (final preservation commit, push, incremental bundle, Google Drive mirror and API checksum upload follow)
- **Compute Mode:** `CPU_ONLY_ZERO_GRADIENT` (Python `3.13.2`, Windows 11, 16 logical cores, single-threaded runs, `0` gradient calls, `0` GPU use)
- **Official Tally:** Archived coded criteria **`9 SUPPORTED / 1 NOT_SUPPORTED`** (`H4b`; `8/10` under the frozen `1f17b55` evaluator) | Strict registered text **`6 SUPPORTED / 4 NOT_SUPPORTED`** (`H1a`, `H2a`, `H3a` coverage/protocol; `H4b` empirical; `H3a` borderline, `7/10` lenient)
- **Confirmatory Seeds (`n = 7`):** `[43019, 43037, 43049, 43051, 43063, 43067, 43093]` | E1 fixture `43003` | **Excluded Pilot Seed:** `[43013]`

## Commit Lineage

| Commit | Role | Notes |
| --- | --- | --- |
| `bbc00b99d4d6074dbce43a6f0b5b557f552fd8bf` | FKC-042 final snapshot (parent) | `7/10` strict / `9/10` coded; verified unchanged via detached archive (`119.7 s`) |
| `aff2420a6bd3151a07ceed90a114817b5e931781` | FKC-043 registration lock | `fkc043/AGENTS.md` + `fkc043/registry/*` (`2026-12-09 23:30:54 +0900`) |
| `be0e95291beec710cf930f7305ea1e3a38666b37` | Pre-run E2 amendment | Spillover targets `(tr, tb)`; original E2 SHA-256 recorded in file; never activated at `--scale 1.0` (`strict_aff2420_per_pool_card_matched = True` on `7/7`) |
| `1f17b555b77c7a72bc1d927da4c0b2a71b7c2fa7` | Core v1.7.0 freeze | `protomind_core/{__init__,__main__,core}.py`, `fkc043/{__init__,run,verify}.py`; `sk_engine.py`, `verifier.py` untouched |
| `7aa48069ac2c5cc8f22bb027592f4bcff56a4b77` | Evaluator fix after Attempt 1 | `sort_keys=True` in E1 `_op_fingerprint` (`run.py:813`, `verify.py:712`); committed after Attempt 1 printed `H1a = NOT_SUPPORTED` |
| `1fab48e96649694dddbe791378f595898960bfdf` | Performance (semantically equivalent) | `_SpineRuleIndex`, memoized normalizer, head-indexed order-preserving `crit_pair`; E2 progress prints in `run.py` |
| `e586c9a509518b4a514ac8c80b4d68e28c4c4acc` | Performance (semantically equivalent); **official run code** | Discrimination-tree candidate index in `_SpineRuleIndex` (`core.py` only, `+80/−75`) |
| *(HEAD after commit)* | FKC-043 final preservation commit | Adds `fkc043/results/*` and official docs; exact SHA in git history and `FKC-043_FINAL_<short>_SHA256SUMS.txt` |

## Stage Status & Measured Wall-Clock Ledger

| Step | Scope / Target | Status | Wall time | Key output |
| --- | --- | --- | ---: | --- |
| Registration lock | `aff2420` | `DONE` | — | E2 amended once pre-run (`be0e952`) |
| Code freeze | `1f17b55` | `DONE` | — | Superseded for execution by `7aa4806`, `1fab48e`, `e586c9a` |
| Attempt 1 | `1f17b55`, `--scale 1.0` | `CANCELLED` | log `23:49:50`–`23:52:28` (cancelled before `23:58:38`) | Printed `H1a=NOT_SUPPORTED`, `H1b=SUPPORTED` (`E1 154.64 s`) |
| Attempt 2 | `7aa4806`, `--scale 1.0` | `CANCELLED` (runtime) | `73 m 31 s` | `E1 150.02 s`; `E2` `43019 3,853.44 s`, `43037 154.91 s`, `43049 81.68 s` |
| Smoke `smoke_043_opt` | `1fab48e`, `--scale 0.1`, seed `43019` | `PASS` | `48.09 s` | `0` semantic diffs vs `7aa4806` smoke |
| Attempt 3 | `1fab48e`, `--scale 1.0` | `CANCELLED` (runtime) | `182 m 18 s` | `E1 89.14 s`, `E2 1,093.13 s`, `E3 73.14 s` (7 coded `SUPPORTED`); `E4 43019` 3 arms; then `ENDO_CARRY_REVISE` P24 subsumption `n = 141,810` for > 2.5 h |
| Diagnostics | scratch copy | `DONE` | `capture_lbs` `488.9 s`; `e4_probe` cancelled at `16 m 05 s` (REVISE `715.75 s`); `py-spy` sampling (`60 s` ×2, `28 m 22 s` background); fuzz and benchmark runs not separately logged | `6/6` captured inputs identical, `3.6×`–`246×` faster |
| Smoke `smoke_043_trie` | `e586c9a` (pre-commit), `--scale 0.1`, seed `43019` | `PASS` | `41.81 s` | `0` semantic diffs vs `smoke_043_opt` |
| **Attempt 4 `official_full_run`** | **`e586c9a`, `--scale 1.0`** | **`PASS`** | **`3,534.89 s`** | Inner `3,518.722 s` (`E1 49.535`, `E2 450.758`, `E3 72.272`, `E4 2,939.269`); coded `9/10` |
| `verify_official_clean` | `fkc043/verify.py --require-clean` | `PASS` | `794.67 s` | Inner `792.181 s`, `clean=True`, `replay=True`, `nf_fallback=172` |
| `hist_regressions_036_042` | `fkc042@bbc00b9`..`fkc036@a6c0866` | `PASS` | `418.51 s` | `OVERALL_HIST_OK=True`; `fkc042 119.7 s`, `fkc041 8.61 s`, `fkc040 31.19 s`, `fkc039 138.9 s`, `fkc038 65.9 s`, `fkc037 26.82 s`, `fkc036 27.31 s` |
| Blind review | `blind-review-fkc043` (read-only reviewer) | `DONE` | Not separately logged (reviewer re-executed E2/E3 at `e586c9a` and E4 `REVISE`/`YOKED` for `4` seeds at `7aa4806` and `e586c9a`, `--scale 1.0`, plus small-scale probes) | **`PASS_WITH_DISCLOSURES`** (`0 CRIT / 3 MAJ / 10 MIN`) |

Pipeline log of the official attempt: `C:/Users/Home1/.mixdog/data/scratch/jobs/task-toolu_01Y6RK6epD8xKKqAFUgzU3Qc~57.stdout.log` (`=== ALL OFFICIAL STEPS PASSED total_wall=4748.07s ===`). Cancelled-attempt logs: Attempt 1 `…/task-01a25b28-6ad3-71a9-935f-baad9ee33f6e.mixdog-65~52.stdout.log`, Attempt 2 `…/task-01a25b28-6ad3-71a9-935f-baad9ee33f6e.mixdog-91~52.stdout.log`, Attempt 3 `…/task-01a25b9c-8175-75f9-8988-708cd4e1e535.mixdog-7~54.stdout.log` (scratch `jobs/` directory). Cumulative measured CPU wall for `--scale 1.0` executions: `≈ 2.6 min + 73.5 min + 182.3 min + 79.1 min ≈ 337.5 min` (Attempt 1 upper bound `≤ 8.8 min`).

## Official-Run Compute Accounting (`--scale 1.0`)

- **E2 revision cost (7 seeds):** verifier db ops `[1,106,142, 961,802, 77,681,024, 396,443, 27,829,162, 31,494,584, 16,925,491]`, wall `[11.09, 2.44, 16.25, 4.55, 5.55, 5.80, 4.12] s`, `0` SK eval allocations.
- **E2 next-round expansion verifier ops by arm (sum over 7 seeds):** see `summary.json → E2_summary_arrays.next_round_vops_by_arm` (`AUTO_REVISE` exceeds `RAW` on `43019` `32.2 M` vs `20.5 M` and `43051` `34.0 M` vs `6.6 M`).
- **E4 total verifier db ops incl. revision (sum over 7 seeds):** `ENDO_FRESH 38,338,358`, `ENDO_CARRY_RAW 425,064,557`, `ENDO_CARRY_REVISE 578,369,376` (of which revision `32,089,265`), `ENDO_CARRY_YOKED_SIZE 373,390,510`, `NO_FEEDBACK 0`. Allocation budget: `0` overshoots across `35` runs.
- **E4 revision audit volume:** `259,386,888` bytes of JSON (write-only archive), `166,238,296` for `43019`.
- **Accounting boundary:** theory/verifier compute is accounted separately from rollout allocations (`charge_theory_to_budget: false`); `0` missing `accounting_boundary` fields (`≥ 6` ledgers per seed in E2, `≥ 1` in E3, `≥ 11` in E4).

## Authoritative File SHA-256 Registry (Official-Run Code, Registry & Results)

```text
4648866d161495dc56d19269733359690ae88804e8b6b0b95263b95ca93a70f4  protomind_core/__init__.py
cc5d32fd0e2884d5ab567cd59521151ac0ebfc7d4e2c125880f3dbe1993fe00a  protomind_core/__main__.py
4782b82659c4c1f8551653f32489efcb2eba54ec311ce3a301355d5c1274deb0  protomind_core/sk_engine.py
362b75c360e7d160cb5b49df0906c78716cb42996d611698800d638b331af767  protomind_core/verifier.py
d319e52f81b662dbdbfe5bf2ca951f729fa12809c175dc446c8dc591d808e169  protomind_core/core.py
ab1a2a75e71e5a904e1f2449ede1a9585957f529ba2f010009e6c72743f9a144  fkc043/__init__.py
1219595319ff7fc5d0141205a1d3706689b192c7f16ff2a94cc227f4cfa6444b  fkc043/run.py
3f4eab34611cc18d10b3df18ff54cf030e6c5a8bd22382f9e5d51fbfe473095b  fkc043/verify.py
5c5dfb23a15058a6e936e19ba7561a7b899a7d703ba2a8b4c5c9e39a44ef00ce  fkc043/AGENTS.md
48533744ad9ebb69de4bbb23a4f21d4d907a026ba9eeb5a39e4b3a66e4170780  fkc043/registry/E1_CORE_V1_7_INTEGRITY_AND_REMEDIATIONS.json
1b1713920b1c9ca98a1f07a5a2cd9bfc17858c86b7dc516b5046bb731508a505  fkc043/registry/E2_SINGLE_CYCLE_REVISION_AND_CROSS_FORM.json
debb9eb252d8ab21f027d847f23232bcdd716af043c948a26bac298a1113a14a  fkc043/registry/E3_COMMON_STATE_PROSPECTIVE_DEVELOPMENT.json
394971cade91c89bf09f7d20ebcb2f31382ef2a5d200a8dbb4a1efbd4445de86  fkc043/registry/E4_CONTINUOUS_CYCLIC_DEVELOPMENT.json
4a8f4024f5eae2c93513a1cd6a25f25e1f5f3cbb8d15a66862712959c7f2ca1d  fkc043/registry/REGISTRATION_SHA256SUMS
8a3463dcf81c9d58577d565683bf6bd0add9f6fc9b39f0cbbdb983ebecfc3143  fkc043/results/run.zip
832552d1acfafb9c26fdb08d740614526da83c2a3f235742661ba4e37258b224  fkc043/results/summary.json
5a5239d7d0d99e3338d6bb8b6f377af05683bf58fbd34e677f32bbe6a8551f33  fkc043/results/SHA256SUMS
```
