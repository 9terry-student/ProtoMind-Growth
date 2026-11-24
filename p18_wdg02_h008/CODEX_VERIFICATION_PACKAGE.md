# P18 H008 — Codex Independent Verification Package

- **Study ID:** `H-P18-H008-FUNCTIONAL-CONCEPT-AND-REVISION`
- **Scientific Status:** `DEVELOPMENT_ONLY / SCIENTIFIC_HOLD`
- **Verification Status:** `NOT_INDEPENDENTLY_VERIFIED` *(self-audit script passing is NOT independent verification)*
- **Branch:** `research/ag-p18-h008-functional-concept-revision` (branched from H007 HEAD `a069df9a56cafb90bb9384846bf35af66040b21d`; H006 HEAD `2662389eafcde5c5d650474c12d366875dfa49a9`, H005 HEAD `ad380f25d538ad70d794422c704ad75c1a99b83d` untouched)

---

## 1. Independent Audit Checklist for Codex (Section 13)

1. **Growth vs Revision confounding:** Verify that `STATIC_WITH_REVISION`, `FIXED_LOWRANK_WITH_REVISION`, `FIXED_CAPACITY_WITH_REVISION`, `REPLAY_NEURAL_WITH_REVISION`, `MOE_WITH_REVISION`, and `GROWTH_WITH_REVISION` all execute the identical shift detector (`win=5`, `q40 > 0.18`, `ratio >= 2.4`), and verify our finding that `STATIC_WITH_REVISION` (`0.0902`) reproduced/beat `GROWTH_WITH_REVISION` (`0.1761`) on `H8_E_SHARED` (falsifying H007's confounded attribution).
2. **Sealed B-end / C-end checkpoint branching:** Verify `branch_checkpoint_sha256` inside `PREDICTION_LOCKS/` and `result.json` matches identically across all arms branched from the same source checkpoint (including RNG state, node counters, weights, failure memory).
3. **Genuine query-path block & restore:** Verify `QUESTION_ABLATIONS_B_SEALED.json` records `["INIT_ENABLED", "BLOCKED", "RESTORED"]` for `Q_PATH_RESTORE` (live flag toggle, not mere mode re-run).
4. **Information boundary (beyond AST import check):** Verify `core.py` and `rivals.py` contain zero `family` parameters in any function/method, and `evaluator.py:goal_start` returns only `{"x", "horizon", "reward_weights", "target"}`.
5. **Epistemic scope & false sharing definitions:** Inspect `EPISTEMIC_SCOPE_AUDIT.json` (`H8_D_SCOPE`) and `FAILURE_MEMORY_AND_REAPPROVAL.json` (`H8_FM_TRAP`, `H8_FM_REVALID`).
6. **Equal-cost rival fairness:** Verify CPU time, parameter count, peak RSS, and replay buffer rows reported in `FACTORIAL_GROWTH_X_REVISION.json` and `WORLD_METRICS.csv`.
7. **Seed hygiene & quarantine:** Verify `evidence/SEED_AUDIT.json` (`overlap_count == 0` across 1,709 prior files / 3,633 prior seeds) and `evidence/EXPOSED_SEED_QUARANTINE.json` (listing `771105` without modifying historical ledgers).
8. **Raw-to-report numerical match:** Re-run `analyze.py` on extracted raw runs from the Drive ZIP and verify exact match with `H008_DEV_REPORT_KO.md`.

---

## 2. Independent Verification Commands

```bash
# 1. Confirm H001-H007 and protected governance paths are completely untouched vs H007 HEAD
git diff --stat a069df9a56cafb90bb9384846bf35af66040b21d -- p18_wdg01_h005 p18_wdg01_h006 p18_wdg02_h007 docs pm_autonomous results

# 2. Run all 20 automated contract & regression tests (H008 + H007 + H006 + H005)
python -m pytest p18_wdg02_h008/test_h008.py p18_wdg02_h007/test_h007.py p18_wdg01_h006/test_h006.py p18_wdg01_h005/test_h005.py -v

# 3. Run H008 automated self-audit check
python -m p18_wdg02_h008.verify_codex_package

# 4. Re-aggregate from extracted ZIP raw/ runs
python -m p18_wdg02_h008.analyze _reverify_out --p1 _runs/phase1_v1 --p2 _runs/phase2_v1 --p3 _runs/phase3_v1 --p4 _runs/phase4_v1
```
