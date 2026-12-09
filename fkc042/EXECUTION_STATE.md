# FKC-042 Execution State & Cost Ledger

- **Phase:** `FKC-042` — Autonomous Development Through Acquired Knowledge (`protomind_core` **v1.6.0**)
- **Branch:** `research/protomind-fkc-042-autonomous-knowledge-dev`
- **Status:** **CONFIRMATORY RUN, STRICT VERIFY, HISTORICAL REGRESSIONS, BLIND REVIEW & DOCS COMPLETE** (ready for final preservation commit, push, incremental bundle, Google Drive mirror, and API checksum upload)
- **Compute Mode:** `CPU_ONLY_ZERO_GRADIENT` (Python `3.13.2`, Windows 11, 0 gradient calls, 0 GPU usage)
- **Official Tally:** Strict registered text **`7 SUPPORTED / 3 NOT_SUPPORTED`** (`H2a`, `H3a` per `MAJ-1`; `H3b` empirical) | Archived coded criteria **`9 SUPPORTED / 1 NOT_SUPPORTED`** (`H3b`)
- **Confirmatory Seeds (`n = 7`):** `[42017, 42019, 42023, 42043, 42061, 42071, 42073]` | **Excluded Pilot Seed:** `[42013]`

## Commit Lineage

| Commit | Role | Notes |
| --- | --- | --- |
| `a6c08666b40d57b974149c9fc6357300bc20cb90` | FKC-036 final snapshot | `3/6`, verified unchanged via detached archive (`31.25 s`) |
| `16fb0ac0e3844e498e6f6345498c3d0fe6e8fd78` | FKC-037 final snapshot | `5/8`, verified unchanged via detached archive (`28.06 s`) |
| `3235e7079b00d3d09bc07f1f13456dfc8ab0447f` | FKC-038 final snapshot | `7/10`, verified unchanged via detached archive (`68.54 s`) |
| `71c6ab8c4d5b24e4a03b311f8516f7404d9fabda` | FKC-039 final snapshot | `10/11`, verified unchanged via detached archive (`141.62 s`); cancelled Attempt 1 ref `f26af9c41b172eb906528ec9c2eb647c69166e77` |
| `f92be29b79b7196d36310511766d89d72fb6d6da` | FKC-040 final snapshot | `9/11`, verified unchanged via detached archive (`33.21 s`) |
| `054b3ffc02eff3097a0ae45a28ccb701a6b0a867` | FKC-041 final snapshot (parent) | `9/12` strict / `10/12` coded, verified unchanged via detached archive (`8.94 s`) |
| `978cab92eb41427efbcfdc74c61e1f3a71ddc55c` | FKC-042 registration lock | `fkc042/AGENTS.md` + `fkc042/registry/*`, locked before any implementation (`0` amendments) |
| `969b21dcdfb4e78b0479b16f2a418d48feadc3f6` | FKC-042 frozen code commit | `protomind_core/{__init__,__main__,core}.py` + `fkc042/{__init__,run,verify}.py`; `sk_engine.py` & `verifier.py` untouched |
| *(HEAD after commit)* | FKC-042 final preservation commit | Adds `fkc042/results/*` and official docs (`RESULTS.md`, `REVIEW_RECORD.md`, `EXECUTION_STATE.md`, `RESUME_HANDOFF.md`); exact SHA recorded in git history and `FKC-042_FINAL_<short>_SHA256SUMS.txt` |

## Stage Status & Measured Wall-Clock Ledger

Pipeline log: `C:/Users/Home1/.mixdog/data/scratch/jobs/task-01a25aac-11bf-71cb-bb6b-1f67beb2a946.mixdog-25~46.stdout.log` (`rc = 0`, total measured wall `3,345.04 s` / `55m 45s`). Pre-freeze pilot (`42013`) and `--scale 0.08` debug smoke runs (`smoke_a` and bug fixes including `reinterp_cache` semantic-equivalence optimization) completed prior to commit `969b21dc` (individual pre-compaction debug timings were not logged separately to disk and are noted here qualitatively to avoid fabricated precision).

| Step | Scope / Target | Status | Wall Time (s) | Key Verification Output |
| --- | --- | --- | ---: | --- |
| Registration lock | `978cab92` (`E1`–`E4` + `AGENTS.md`) | `DONE` | — | `0` post-lock amendments |
| Code freeze | `969b21dc` (`protomind_core` v1.6.0, `fkc042`) | `DONE` | — | `code_or_registry_dirty: false` |
| `smoke_b_clean` | `--scale 0.08`, head `969b21dc` | `PASS` | `355.29` | Inner `354.956 s` (`E1` `8.992`, `E2` `239.157`, `E3` `6.785`, `E4` `99.872`), `9/10` coded, `run.zip` `ced0611c…` (`371,961 B`) |
| `verify_smoke_b_clean` | `verify.py --require-clean` (`0.08`) | `PASS` | `31.87` | Inner `31.703 s`, `clean=True`, `replay=True` |
| `determinism_a_vs_b` | `smoke_a` vs `smoke_b` (`0.08`) | `PASS` | `0.54` | `members=6`, `e1_e4_zero_semantic_diffs=True` |
| `official_full_run` | `--scale 1.0`, head `969b21dc` | `PASS` | `2,358.69` | Inner `2,356.864 s` (`E1` `20.840`, `E2` `808.137`, `E3` `210.866`, `E4` `1,316.693`), `9/10` coded (`H3b` `NOT_SUPPORTED`) |
| `verify_official_clean` | `verify.py --require-clean` (`1.0`) | `PASS` | `286.94` | Inner `286.672 s`, `clean=True`, `replay=True` (`survival 42017`), `e2={horns:37, cond:455, bridge:92, glr:642, ren_bfs:31091}`, `e3={eqs:996, traces:12173, antic:28}`, `e4={traces:28323, nf_eval:28316, nf_fb:7, laws:53799}` |
| `hist_regressions_036_041` | `fkc041@054b3ff`..`fkc036@a6c0866` | `PASS` | `311.72` | `OVERALL_HIST_OK=True`; `fkc041` `8.94 s`, `fkc040` `33.21 s`, `fkc039` `141.62 s` (`10/11`), `fkc038` `68.54 s` (`7/10`), `fkc037` `28.06 s` (`5/8`), `fkc036` `31.25 s` (`3/6`) |
| `blind-review-fkc042` | `task_agent_mxg4vefr_h` (read-only) | `DONE` | — | `PASS_WITH_DISCLOSURES` (`0 CRIT / 1 MAJ / 8 MIN`); strict `7/10`, coded `9/10` |

## Confirmatory Allocation & Verifier-Op Accounting (`--scale 1.0`)

- **E2 Scoped Discovery Verifier DB Ops (14 runs):** `survival` `112,358,745` (`mean 16,051,249.3`); `uniform` `167,731,881` (`mean 23,961,697.3`); subtotal `280,090,626`.
- **E2 Expansion Arm Verifier DB Ops (14 runs × 5 arms):**
  - `survival`: `LAW_ONLY_ITER` `13,842,475`, `LAW_ONLY_EXTENDED` `63,918,006`, `UNIFIED_GL_REDUCE` `14,368,042`, `UNIFIED_GL_BOTH` `4,866,978`, `UNIFIED_WITH_COND` `14,524,366` (subtotal `111,519,867`).
  - `uniform`: `LAW_ONLY_ITER` `2,264,551`, `LAW_ONLY_EXTENDED` `3,494,020`, `UNIFIED_GL_REDUCE` `2,874,217`, `UNIFIED_GL_BOTH` `4,710,408`, `UNIFIED_WITH_COND` `3,182,834` (subtotal `16,526,030`).
- **E4 Rollout Allocations & Endogenous Verifier DB Ops (28 runs, cap `1,800,000` allocs/run, `0` violations):**
  - `NO_FEEDBACK`: `exec_allocs = 12,595,265` (`mean 1,799,323.6`), `endo_verifier_db_ops = 0`.
  - `ENDO_BASE`: `exec_allocs = 12,592,682` (`mean 1,798,954.6`), `endo_verifier_db_ops = 3,463,543` (`mean 494,791.9`).
  - `ENDO_UNIFIED_FRESH`: `exec_allocs = 12,594,912` (`mean 1,799,273.1`), `endo_verifier_db_ops = 24,639,274` (`mean 3,519,896.3`).
  - `ENDO_UNIFIED_CARRY`: `exec_allocs = 12,597,967` (`mean 1,799,709.6`), `endo_verifier_db_ops = 133,302,233` (`mean 19,043,176.1`; primary E4 wall-time driver, `2.0x–15.8x` `FRESH` per seed).
  - **E4 Grand Total:** `exec_allocs = 50,380,826`, `endo_verifier_db_ops = 161,405,050`.
- **Note on Accounting Boundary:** Theory/verifier compute is configured with `charge_theory_to_budget: false` and accounted separately from rollout `exec_allocs`.

## Authoritative File SHA-256 Registry (Frozen Code, Registry & Results)

```text
7ad1877492e242b4b41398e308d559baccd95e01c560772dbc314b6cdb4e2190  protomind_core/__init__.py
4e1102a8efb61d1108eee11dac949966db59ec3223739c3759b1595cd9864c79  protomind_core/__main__.py
4782b82659c4c1f8551653f32489efcb2eba54ec311ce3a301355d5c1274deb0  protomind_core/sk_engine.py
362b75c360e7d160cb5b49df0906c78716cb42996d611698800d638b331af767  protomind_core/verifier.py
470b1f6df32901b93959ebf8034bc6c475c7deeb8580ce5f59fdb29353b61467  protomind_core/core.py
d6b4447200ba18aee7bfbdacc91357032acbcf70b607669d55e03ed1b4756d95  fkc042/__init__.py
9098bfc68540dbc9d0937c15938bed51456d065b17ca3d811878509e3cad3b3d  fkc042/run.py
cb083a205092723eaf5f7d0fc869c6e1d11b7951dd8f5758ca97d0ab38fc92d4  fkc042/verify.py
5be42c62c8bdc6796608c49a1710c98a879acd63c743660272398c884fd12e36  fkc042/AGENTS.md
b6d4e15b4f4ff20da23fccdbc927ca3757dbade8b57cc420e325df0d91db23c0  fkc042/registry/E1_CORE_V1_6_INTEGRITY_AND_REMEDIATIONS.json
463d745439249ffeee82ccee2cc4e585d9848949c4c428e73576a34072de6716  fkc042/registry/E2_CROSS_FORM_AND_CONDITIONAL_PARTICIPATION.json
92e8099617eb9207ba489fdbd919226a77312cb02222a2360ad276e38a38b2a1  fkc042/registry/E3_PROSPECTIVE_LAW_AND_EDGE_DEVELOPMENT.json
f34cc734d9416f200cc426e14b9559bbd81146a9b3a4497fca17ccf30a28e166  fkc042/registry/E4_STABLE_CONTINUOUS_DEVELOPMENT.json
939414758abc777196cbda2f2a82cb621a7bf408579917d6e31dd9dc4d3eee43  fkc042/registry/REGISTRATION_SHA256SUMS
9e3be74b79deab26d3c381196be2fd37fe573e00fcbbcd20be9460c83508c7af  fkc042/results/run.zip
fce585c028f55fbfd2418d1ebc81ec6a2c333f50e65239cf479c6f7c78e77321  fkc042/results/summary.json
```
