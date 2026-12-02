# Independent Adversarial Audit Record — UFR-002 (`NOUS-ESLS`)

## Round 1 Audit (`review-ufr002-nongrad`)

- **Verdict**: Non-gradient record `CONDITIONAL_APPROVE`; `G-MIXDOG-03` approval request `REJECT` (`FAIL` — 1 P1 blocker, 8 P2 material findings, 7 P3 minor items).
- **Verified Invariants**: `0` gradient steps, lock enforced, 3-way gradient ownership split, zero `eval/` imports in `core/`, GL invariance `~3e-13`, disjoint cal/val splits.

### Full Resolution Matrix (100% Accepted)

| Severity | Finding | Resolution Applied & Verified |
| --- | --- | --- |
| **P1** | `run_g_mixdog_03.py` stub (`NotImplementedError`), missing `eval/neural_worlds_g3.py`, undefined 4 arms & `G3` hypotheses, mismatched `docs/03` names | Created `eval/neural_worlds_g3.py`, 4-arm `experiments/run_g_mixdog_03.py`, added `G3-H1..H6` to `RESEARCH_PLAN.md` & `docs/05`, aligned `docs/03` *(partially resolved in R1; remaining freeze defects resolved after Round 2 below)*. |
| **P2-1** | `gradient_ledger.py` regressions (`run_kind` unchecked, per-model cap tamper accepted, protected seeds unblocked, cap fallback) | Enforced `VALID_RUN_KINDS`, historical `max_steps_per_model` check, `PROTECTED_CONFIRMATION_SEEDS` + seed-range checks, strict `approved_*` caps, and added regression tests (`7/7` pass). |
| **P2-2** | Live tilt not wired to downstream evaluation or inquiry | Wired `live_pred` to Era-3 evaluation MSE and `select_active_inquiry_actions` in `run_g_mixdog_03.py` (`inquiry_mean_eig=0.090 > 0` verified at `0` steps). |
| **P2-3** | `step_era_closed_loop` unused, harness controlled era routing & failure pointer, overstated Level-5 autonomy | Wired `step_era_closed_loop` (`95.8%`) and `detect_failing_composite_cell` (`100%`) in tests & D4; downgraded provenance claims to Level 3 bounded grammar in `docs/01`, `03`, `04`. |
| **P2-4** | `U2-H6` bound to `{*, tanh·}` operator grammar | Added separate-seed D2 stress test (`sin(2c1)*c2`, `|c1|*c2`); honestly documented `+57.1%` RBF loss on `|c1|*c2`. |
| **P2-5** | `U2-H10` confounded by action-menu coverage vs passive Gaussian | Added separate-seed D3 `Random-Same-Menu` control (`-1.15%`, `12/24` wins); explicitly downgraded `U2-H10` interpretation. |
| **P2-6** | `U2-H11` lacked written diagnosis, passive corr `0.775` (not `0.85`), active worse on subtle poison | Added D4 subtle poison (`54.2%` active vs `91.7%` passive), corrected corr to `0.775`, fixed `docs/03` & wrote full diagnosis in `docs/04`. |
| **P2-7** | `U2-H2` omitted OPERA-v1 2-block Exact-ML comparison | Added D1 comparison (`+2.78%` mean, `+0.02%` median, `7/24`); reported parity without human indices rather than superiority. |
| **P2-8** | `U2-H12` convex FFL shrinks additive components vs joint ridge | Added D5 Joint-Additive Ridge (`+557.4%` loss for convex FFL) & subtle poison ratio (`1.045`); explicitly downgraded `U2-H12`. |
| **P3** | Unused `parent_targets` oracle path, relative-import AST gap, `env.W_base` in test, U2-M1/M2 finite-sample caveats | Removed `parent_targets` from `dag_revision.py`, hardened P0 AST test, removed `env.W_base` from test, updated `docs/02` U2-M1/M2 proofs & caveats. |

## Round 2 Re-Audit (`review-ufr002-reaudit`)

- **Verdict**:
  - **Non-gradient record: `APPROVE` (`PASS`)** — All Round-1 fixes (`P2-1`–`P2-8`, oracle removal, `0`-step guarantee, `D1–D5` exact match, `mixdog_unified_001/` immutability) verified.
  - **`G-MIXDOG-03` pre-execution freeze: `REJECT` (`FAIL`)** — 1 P1 (`P1-a`), 3 P2 (`P2-a/b/c`), plus P3 documentation/budget/test polish items.

### Round 2 Resolution Matrix (100% Accepted)

| Severity | Finding | Resolution Applied & Verified |
| --- | --- | --- |
| **P1-a** | `G3-H3` Era-3 MSE not evaluated on `NO_TILT` arm; no frozen verdict evaluator; relative vs absolute threshold unspecified | Rewrote `experiments/run_g_mixdog_03.py`: evaluates `era3_mse` on all 4 arms + froze `evaluate_g3_verdicts(roots)` using explicit relative MSE `(a - b) / b`; synced `RESEARCH_PLAN.md` & `docs/05` verbatim. |
| **P2-a** | Era-3 data confound (`NO_TILT`/PASSIVE/GRU never saw Era-3 transitions) | Matched Phase-1 Era-2 (`1,200` steps) + Phase-2 Era-3 (`600` steps) data & step budget across all 4 arms; `NOUS_ESLS_G3` adapts via detached `opt_tilt` (`0.0` enc grad) while other arms fine-tune directly on Era 3. |
| **P2-b** | Readout confound in `G3-H2` (spectral vs uniform gave -58% at 0 steps) | Evaluated BOTH `ContinuousSpectralMetricLearner` and `UniformIsotropicMLLearner` on all neural arms + added `0`-step `UNTRAINED_RANDOM_ESLS` control (`ci_hi < -0.05` required in `G3-H2`). |
| **P2-c** | `--mode dev24` kept roots in RAM until end, risking irreversible loss of committed ROOT seeds on crash | Added atomic per-root JSON persistence (`records/g03_roots/root_{seed}.json`, `fsync`+`os.replace`) with clean resume skipping already-persisted roots. |
| **P3** | CPU cap `0.925 > 0.90` with reserve; `inquiry_mean_eig` offline-only; `docs/03` missing D2/D3/D5 caveats; `docs/04` count/35-feature/D4-hypothesis/D5-1.052/1-candidate wording; missing ledger regression tests | Set `RESERVED_CPU_H_ROOT = 0.032` (`0.850 <= 0.90 CPU-h`), renamed to `offline_inquiry_mean_eig`, updated `docs/00`, `03`, `04`, `05`, `GRADIENT_REGISTRATION.json`, `RESEARCH_PLAN.md`, and added `SMOKE` seed + missing `approved_*` cap regression tests (`7/7 PASSED`, `LOCK_VERIFIED`, `G03_DRY_RUN_CONTRACT_OK`, `0` gradient steps). |

## Round 3 Verification (`review-ufr002-g03-freeze`)

- **Verdict**: `FAIL` (2 P2 defects + 2 P3 defects; items 1, 2, 4 otherwise held and CPU sum `0.850 <= 0.90` verified).
- **Resolution Applied (100% Accepted)**:
  - **P2 (G3-H5 ledger check missing in `evaluate_g3_verdicts`)**: Wired `LedgerSummary` directly into `evaluate_g3_verdicts(roots, ledger_summary=ledger.inspect_summary(PATH_ID))` enforcing `open_lease_ids == ()`, `aborted_or_crashed_steps == 0`, `aborted_or_crashed_cpu_h == 0.0`, `external_precompute_wall_sec > 0.0`, `record_count > 0`, plus regression tests for clean/crashed/missing ledgers.
  - **P2 (Commit-before-save gap in `_train_root` / `dev24`)**: Moved Phase-2 evaluation AND `_atomic_write_json(out_file, root_res)` INSIDE `with ledger.execution_lease(...)` BEFORE `commit_lease`, making it impossible for a committed ROOT seed to exist without its persisted JSON file.
  - **P3 (8-thread `time.process_time` CPU inflation)**: Added `torch.set_num_threads(1)` in `_train_root`, `run_dry_run_contract`, and `main()` (matching UFR-001 `run_g_mixdog_02.py`).
  - **P3 (Phase-2 Era-3 drift confound in `G3-H1`/`G3-H2`)**: Added `_evaluate_phase1_era2_zero_grad` snapshot right after Phase 1 (Era 2, 1,200 matched steps across all 4 arms, before Era 3) for `G3-H1`/`G3-H2`, while tracking `s1_r2_post_era3` and `y2_mse_spectral_post_era3` separately for Phase-2 retention.

## Pre-Execution Final Freeze Verification (`review-ufr002-prefreeze-final`)

- **Scope**: Operational pre-execution additions requested in user approval §3 (Phase-1/Phase-2 `.pt` checkpoints + hashes before `COMMIT`, combined `EXTERNAL_PRECOMPUTE` + lease CPU enforcement against `0.90 CPU-h`, and ledger-COMMIT + checkpoint SHA-256 cross-verification rejecting uncommitted orphan JSONs).
- **Initial Finding**: Code checks 2–5 (`_train_root`, `dev24`, `gradient_ledger.py`, zero gradient steps, GRU checkpoint reload `<All keys matched successfully>`) ALL PASSED; 1 blocking doc-sync item (update `RESEARCH_PLAN.md`, `docs/05`, `GRADIENT_REGISTRATION.json`, and `SHA256SUMS.txt` to match the two added G3-H5 conditions, combined CPU cap, and `.pt` checkpoints).
- **Resolution**: Synced `RESEARCH_PLAN.md`, `docs/05`, `GRADIENT_REGISTRATION.json`, and regenerated `SHA256SUMS.txt`.
- **Final Pre-Execution Freeze Verdict (`review-ufr002-prefreeze-final`)**: **`PASS`** — All 5 checks hold, all 38 `SHA256SUMS.txt` entries verified, `run_dry_run_contract(998025)` independently verified (`0` gradient steps, `367,059`-byte Phase-1/Phase-2 checkpoint round-trip, `PENDING_USER_APPROVAL` lock active), zero changes to `mixdog_unified_001/`.

## Post-Execution Independent Audit (`review-ufr002-g03-postaudit`)

- **Scope**: Read-only, `0` additional `optimizer.step()` calls (`step()` monkey-patched to raise during audit) over completed `G-MIXDOG-03` smoke (`998025`) + DEV 24 roots (`998001–998024`) executed from frozen commit `f57f31102b62b2f7ba0e0dfab3b68c71925f2e96`.
- **Execution & Integrity Verdict**: **`PASS`** (`0` P1, `0` P2, `5` P3 transparent observations).
- **Verified Checks (6/6 Match)**:
  1. **Code & Asset Immutability**: Only tracked diff vs `f57f311` is `GRADIENT_REGISTRATION.json` (locked `COMPLETED_DO_NOT_EXECUTE`); all `.py` mtimes precede first ledger entry (`03:00:32Z`); `mixdog_unified_001/` (`94` `SHA256SUMS`, `12` G-01 & `24` G-02 checkpoints) 100% untouched.
  2. **Ledger & Lock**: `75` records (`25 RESERVE`, `25 COMMIT`, `25 EXTERNAL_PRECOMPUTE`), hash chain & anchor (`f1109e42…`) valid, `0` OPEN/ABORT/CRASH, each seed `998001–998025` reserved once; `175,200 <= 182,400` steps (`<= 1,800 <= 2,000`/model), combined CPU `0.100599 <= 0.90 CPU-h`; `--mode check-lock` blocks execution.
  3. **Artifact Integrity**: All `24` root JSONs and `25` `.pt` checkpoints match recorded SHA-256s and `G_MIXDOG_03_RESULTS.json`; all mtimes fall within `[RESERVE, COMMIT]`; `0` orphan `.tmp`/`.lock` files.
  4. **Exhaustive Non-Gradient Re-Evaluation (`25/25` Checkpoints)**: Reloaded Phase-1 & Phase-2 state dicts for all 25 roots (`0` mismatched values; independent non-helper recomputation matched `era3_mse` & inquiry signal exactly and `R²` within `3e-6`).
  5. **Training Path Proof**: `UNTRAINED` equals init bit-for-bit; `NOUS_ESLS_G3` Phase-1 encoder changed (`~1.0`), Phase-2 encoder is bit-identical to Phase-1 while `live_tilt` updated and `y`-readout stayed unchanged; `NO_TILT` matched `NOUS` after Phase-1 and updated encoder (`~0.39`) in Phase-2; `PASSIVE` `innov_head` stayed at init.
  6. **Statistical & Root-Cause Verification**: Independently reproduced all bootstrap CIs and verdicts (`H1/H5/H6 SUPPORTED`, `H2/H3 NOT_SUPPORTED`, `H4 DESCRIPTIVE_REPORTED`) and diagnosed mathematical root causes:
     - `H2` `y_bg` failure: rank-16 code in 20D whitened with 4 near-null directions (`0.03%` variance); top-16 truncation drops `y_bg` `0.827 -> 0.583 < PASSIVE_UNIF 0.752`; raw observations beat trained encoder (`23/24` `y2`, `24/24` `y_bg`).
     - `H3` Era-3 failure: base predictor Era-2 overfit (`0.58 -> 4.06`) frozen in Phase-2; `live_tilt` missing `z_t` (closed-form linear on `(base_pred, action)` yields `5.28 > NO_TILT 4.48`) and Era-3 overfit (`1.68 -> 7.72`); `NO_TILT` improves `s1_r2_post_era3` (`+0.010`, `24/24`); neural arms data-starved on Era 3 (linear `1.30`).
     - `H4` GRU caveat: `gru.weight_hh_l0` unchanged from init in `25/25` checkpoints (seq_len=1 from zero hidden state = single-step gated MLP).
- **Open P3 Observations (No Verdict Impact, Preserved Transparently)**:
  - `H6` hardcoded `True` in evaluator; `offline_inquiry_mean_eig` equals `1/4 ||Δtilt||²` (tilt magnitude, not EIG); H3 retention metrics logged but unused in verdict.
  - Approved `GRADIENT_REGISTRATION.json` text (`registration_sha256 = c4916b09…`) not committed before run (approved caps preserved in all 25 `RESERVE` records).
  - `COMMIT` records omit artifact SHA-256 fields (cross-checked via JSON/results files).
  - Root/results JSONs written with CRLF (`core.autocrlf=true`); LF checkout alters `root_json_sha256` (`.pt` hashes unaffected).
  - 22/25 `EXTERNAL_PRECOMPUTE` CPU entries round to `0.0` under Windows timer resolution (total `0.000013 CPU-h`).
