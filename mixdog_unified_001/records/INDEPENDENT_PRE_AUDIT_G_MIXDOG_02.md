# Independent Adversarial Pre-Execution Audit Record: G-MIXDOG-02

- **Study**: PROJECT PROTOMIND — NOUS-JEPA — MIXDOG UNIFIED FOUNDATIONAL RESEARCH 001
- **Target Path**: `G-MIXDOG-02` (Pre-Execution Frozen Snapshot, **0 gradient steps executed**)
- **Auditor**: Independent Read-Only Adversarial Reviewer (`review-pre-g02`)
- **Date (KST)**: 2026-12-02
- **Audit Scope (9 Criteria, Directive §6–§7)**:
  1. Alignment of preregistered hypotheses (`G2-H1..G2-H6`) with runner and verdict evaluator
  2. Fairness of `RandomOp-Matched` control (output RMS, unit innovation energy, independent gating, distractor caveat)
  3. `MatchedStrongGRU` learning path, bottleneck gradient flow, step/parameter parity, and readout symmetry
  4. Core/eval P0 AST boundary and observable `(O_t, A_t)` information boundary
  5. Per-source information preservation (`s0..s3`) and `y_bg_control` safety
  6. 3-way gradient ownership (`y->shared`, `tilt->shared`, `tilt->y`, runtime optimizer-parameter guard)
  7. Data separation (Prior Eras 1–4 vs Era 5 train/val/test vs Era 6; `few_idx` episode spread; cross-root RNG independence)
  8. Single-authority pre-commit lease ledger (`core/gradient_ledger.py`): cross-process concurrency, crash/SIGKILL accounting, CPU-h cap enforcement, anchor tamper/truncation detection, step budget arithmetic (`182,400`)
  9. Code-vs-doc and registry consistency (`docs/04`, `docs/07`, `docs/08`, `GRADIENT_REGISTRATION.json`, `SEED_REGISTRY.json`)

---

## Audit Progression & Final Verdict

| Round | Verdict | Gate | Findings | Outcome |
|---|---|---|---|---|
| **Round 1** | **REJECT** | FAIL | **1 P1, 7 P2, 8 P3** | All 1 P1, 7 P2, and 8 P3 accepted by Lead and fixed at root cause |
| **Round 2** | **CONDITIONAL_APPROVE** | FAIL | **0 original P1/P2 remaining; 1 new P2 regression** (commit-before-save crash window with duplicate-ROOT block) | Fixed cleanly by moving diagnostics/checkpoint/root-JSON inside `execution_lease` before `COMMIT` + concurrent OPEN-seed block + monotonic 1-record forward anchor heal + regression test |
| **Round 3 (Final)** | **APPROVE** | **PASS** | **0 P1, 0 P2 remaining** (4 non-blocking operational P3 notes logged transparently below) | Ready for frozen commit and user approval review (0 gradient steps maintained) |

---

## Round 1 Findings and Verified Structural Repairs

### P1 Blocker (Resolved)
1. **P1-1 (Asymmetric JEPA vs GRU Readout in `G2-H2`)**:
   - *Finding*: JEPA arms were evaluated via tuned `ExactMarginalLikelihoodSlabReadout` on standardized coordinates, while `MatchedStrongGRU` was scored via fixed `ridge=1.0` on raw tanh `code_14d` and raw `hidden_44d` (mismatching `docs/08`).
   - *Fix*: Added `ExactMarginalLikelihoodSlabReadout.standardize_pair()` and `ExactMarginalLikelihoodSlabReadout.fit_isotropic()` (`core/neural_opera_g2.py`), standardized GRU `code_14d` & `hidden_44d` strictly from observable train split stats, switched primary `G2-H2` GRU comparisons to `y2_exact_ml_code_14d_mse` and `y2_exact_ml_hidden_44d_mse`, and added like-for-like isotropic ML probes (`factored_probe_iso_ml_14d_full_vs_gru_code14` and `vs_gru_hid44`). Synchronized `docs/07` & `docs/08`.

### P2 Findings (All 7 Resolved)
2. **P2-2 (CPU-h cap unchecked mid-lease and at COMMIT; non-conservative abort CPU)**:
   - *Fix*: Enforced mid-lease `elapsed_cpu_h <= min(reserved_cpu_h, remaining_cpu_cap_h)` in `ActiveLease.consume_step()`, enforced `other_cpu + actual_cpu_h <= max_cpu_hours` at `commit_lease()` (recording fail-closed `ABORT` on overrun), and charged `max(actual_cpu_h, reserved_cpu_h)` on unverified `abort_lease()`.
3. **P2-3 (Ledger truncation or deletion silently refunded budget)**:
   - *Fix*: Added atomic monotonic sidecar anchor (`<ledger>.anchor.json`) verified on every read; missing ledger with anchor, missing anchor for non-empty ledger, or truncated/diverged tip all fail closed with `GradientAuthorizationError`. Explicitly stated the dual-delete OS boundary in `docs/07` Proposition 3.
4. **P2-4 (`commit_lease`/`abort_lease`/`reconcile_crashed_lease` wrote to disk before validating OPEN status)**:
   - *Fix*: Added `_find_open_lease_unlocked()` pre-write validator; invalid close/reconcile calls raise `GradientAuthorizationError` with 0 bytes appended.
5. **P2-5 (Pre-flight checks called `reserve_lease()` on real ledger, leaking crash margin after approval)**:
   - *Fix*: Migrated `run_p0_boundary_check.py`, `run_g_mixdog_02.py --dry-run-contract`, and `tests/test_g_mixdog_02_contract.py` to isolated temporary scratch ledgers; real `G_MIXDOG_02_AUTHORITY_LEDGER.jsonl` is never touched or created pre-approval.
6. **P2-6 (`G2-H4` poison probe calibrated and evaluated on the same `va_e`)**:
   - *Fix*: Split `_run_poison_probes_g2` into strictly disjoint `va_cal` (`offset=6001`) for calibration and held-out `va_eval` (`offset=6501`) for evaluating both `clean_mse` and `defended_mse`.
7. **P2-7 (`G2-H6` conflated 4-era diversity with 4× sample count)**:
   - *Fix*: Added `bank_1era_matched` (4 disjoint Era-1 splits × 480 = 1,920 train + 640 Era-1 val, 4 operators) matching `bank_full` 1-to-1 in sample count and ensemble size; switched `G2-H6` primary test to `log(MSE_4era / MSE_1era_matched)`.
8. **P2-8 (`RandomOp-Matched` distractor caveat)**:
   - *Fix*: Narrowed causal claim in `docs/07` Definition 3 & §2.5 to explicit two-control triangulation requiring `OPERA-G2-Full` to beat BOTH `RandomOp-Matched` (equal-energy wrong prior) AND `Passive-JEPA-G2` (zero distractor).

### P3 Findings (All Addressed)
- Clarified GRU 4-step observable window vs JEPA 1-step input in `docs/07`, `docs/08`, and `GRADIENT_REGISTRATION.json`.
- Fixed `docs/04` §4 citation (`experiments/run_nongrad_suite.py`), `docs/07` Definition 3 ensemble RMS rescale wording, `1e-6` RMS tolerance in `--dry-run-contract`, `step 600 -> step 1200` docstring, AST file count (`23`), and tilt-head docstring.
- Replaced `root+11`/`root+99` bank seeds with disjoint `root*1009+...` seeds (zero cross-root RNG coupling).
- Allocated dedicated non-reporting smoke seed `996037` (`SEED_REGISTRY.json`) with cost/ownership-only smoke stdout (never leaks reporting DEV roots `996013–996036`).
- Added stale lockfile fail-closed check (`stale_lock_sec=60.0`), `registered_max_steps_per_model` check, and duplicate `ROOT` seed prevention.

---

## Round 2 Regression Caught & Resolved (Round 3 APPROVE)

- **New P2 Regression (Commit-Before-Save Deadlock)**:
  - *Finding*: Because `run_single_root_g2` exited `execution_lease` (committing `root_seed`) before running Era-6/poison diagnostics, `torch.save`, and atomic `root_{seed}.json` write, a crash during persistence left the root `COMMIT`ted without `root_{seed}.json`, causing duplicate-ROOT block on restart.
  - *Fix*: Moved Era-6/poison diagnostics, atomic checkpoint save (`root_{seed}.pt.tmp -> .pt`), and atomic root-JSON save (`output_json_path` `tmp -> replace`) inside `with ledger.execution_lease(...)` prior to `COMMIT`; blocked concurrent `OPEN` duplicate `ROOT` seeds; added strictly monotonic 1-record forward anchor crash healing; added regression test `test_save_crash_inside_lease_aborts_so_root_resumes_and_anchor_heals_1_step_forward`.
  - *Round 3 Verification*: Reviewer confirmed fix cleanly resolves the P2 regression with no new regressions above P3 → **Final Verdict: `APPROVE` (Review gate: `PASS`)**.

---

## Remaining Non-Blocking Operational P3 Notes (Logged Transparently)
1. **Hard-kill (`SIGKILL`) recovery procedure**: If a process is killed outright mid-root, its lease remains `OPEN` and blocks retrying that seed until `ledger.reconcile_crashed_lease("G-MIXDOG-02", lease_id)` is invoked (conservatively charging 100% of reserved steps). Documented in `docs/08` §6.
2. **Smoke save path**: `--smoke` runs with `save_checkpoints=False` and `output_json_path=None` (does not write to reporting directories); persistence paths are plain Python/PyTorch `state_dict` atomic replaces exercised on `root_996013`.
3. **Commit failure after JSON write**: If `COMMIT` fails after atomic root JSON write (e.g., CPU-cap exceeded), the lease charges full budget and blocks subsequent reservations; manual ledger check confirms all 24 completed roots match 24 `COMMIT` records.
4. **First-record crash window**: A crash strictly between the very first ledger append and initial anchor creation fails closed (`anchor missing`) with 0 training steps executed.

---

## Runtime 0-Gradient Verification Summary (Lead Execution via Terminal)
- `python -B mixdog_unified_001/experiments/run_p0_boundary_check.py`: **PASS** (AST 23 files, 0 violations; G-01/G-02 scratch-ledger lock checks PASS; 8 seed ranges, 0 collisions; 0 gradient steps).
- `python -B mixdog_unified_001/experiments/run_g_mixdog_02.py --dry-run-contract`: **PASS** (`smoke_seed=996037`, `measured_gradient_steps=0`, `out_rms_rel_diff=1.78e-16`, `unit_innov_energy=1.0000001` across all 3 JEPA arms, `gru_bottleneck_grad_norm=0.03867`, held-out poison `defended/clean=1.0044`, 3-way ownership `0.0`).
- `python -B -m unittest discover -s mixdog_unified_001/tests -p "test_*.py"`: **31/31 OK** (`test_core_unit.py` 18/18 + `test_g_mixdog_02_contract.py` 13/13; real `G_MIXDOG_02_AUTHORITY_LEDGER.jsonl` absent/untouched).
