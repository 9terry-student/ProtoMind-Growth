# P18 H007 / WDG-02 — Codex Independent Verification Package

- **Study ID:** `H-P18-H007-AUTONOMOUS-RELATIONAL-STRUCTURE-GROWTH`
- **Program Label:** `World Discovery / WDG-02` (proposed development label; distinct from ratified governance)
- **Scientific Status:** `DEVELOPMENT_ONLY / SCIENTIFIC_HOLD`
- **Verification Status:** `NOT_INDEPENDENTLY_VERIFIED` (passes self-audit script only; awaiting independent external Codex audit)
- **Branch:** `research/ag-p18-h007-structural-growth` (branched from H006 HEAD `2662389eafcde5c5d650474c12d366875dfa49a9`; H005 protected HEAD `ad380f25d538ad70d794422c704ad75c1a99b83d`)

---

## 1. Scope & Non-Overclaim Contract

Codex is invited to independently verify—and actively attempt to falsify—the following claims and artifacts:
1. **Zero information leakage:** `core.py`, `rivals.py`, and `study.py` never import `world.py` or `evaluator.py` (process boundary enforced via separate-process JSON-RPC `evaluator.py`).
2. **Zero task-specific structural hardcoding:** `core.py` contains no task-specific condition variables, thresholds, shared output subsets, or shift times (all growth operators use generic degree-2 polynomial gates, coordinate-invariant PCA minor-axis sign-consistent correlation, Mahalanobis leverage, and 40th-percentile windowed revision).
3. **Code/protocol freeze across staged phases:** `phase1_v1`, `phase1_seedfix_v1`, `phase2_v1`, and `phase3_v1` all ran on identical SHA-256 hashes for `core.py`, `world.py`, `evaluator.py`, `rivals.py`, and `study.py`.
4. **Seed audit & quarantine transparency:** Primary 36-world panel has `0/3,595` overlaps with historical/confirmation seeds (`evidence/SEED_AUDIT.json`). The single pre-recovery seed `W5_A_771105` that collided with `results/v07_seed_registry.json` (`confirmation[17].planning_env_seeds`) is preserved intact in raw evidence and reported transparently alongside its same-subtype replacement `W5_A_771108`.
5. **Exact causal ablation identity & sensitivity:** In all 36 worlds, `RESTORE_ORIGINAL` matches `selected` to `< 1e-12`, `SEVER_UNRELATED_EDGE` has exact `0.0000` delta, and `REMOVE_NODE` / `RANDOM_NODE` / `PERTURB_SEMANTICS` degrade predictions and multi-step goals where structures are active (especially `W5_E` and `W5_A`).
6. **Honest counterexample disclosure:** Verify that all unfavorable results (`W5_A` bilinear MSE vs `FIXED_CAPACITY_MATCH`/`REPLAY_NEURAL`, `W5_A` `Q_STRUCT_GUIDED_Q` vs `Q_RANDOM_Q`, `W5_D` 3/6 spurious `SHARED_FACTOR` & 3/12 missed abstentions, `W5_F` 1/6 false local gate) are present verbatim in `WORLD_METRICS.csv` and `H007_DEV_REPORT_KO.md`.

---

## 2. Independent Verification Commands

Run from repository root after checking out `research/ag-p18-h007-structural-growth`:

```bash
# 1. Verify H005 & H006 protected directories are completely untouched vs H006 HEAD
git diff --stat 2662389eafcde5c5d650474c12d366875dfa49a9 -- p18_wdg01_h005 p18_wdg01_h006 docs pm_autonomous

# 2. Run all 15 automated contract & regression tests (H007 + H006 + H005)
python -m pytest p18_wdg02_h007/test_h007.py p18_wdg01_h006/test_h006.py p18_wdg01_h005/test_h005.py -v

# 3. Run automated H007 package & artifact audit
python -m p18_wdg02_h007.verify_codex_package

# 4. Re-aggregate from archived raw runs (after extracting ZIP raw/ to _runs/)
python -m p18_wdg02_h007.analyze _reverify_out _runs/phase1_v1 _runs/phase1_seedfix_v1 _runs/phase2_v1 _runs/phase3_v1

# 5. Independently verify H006 audit corrections from raw H006 runs (if available)
# Compare TRANSFER_ABLATIONS.json vs H006_INDEPENDENT_AUDIT_CORRECTIONS_KO.md
```

---

## 3. Known Caveats & Items Explicitly NOT Claimed

- Passing `verify_codex_package.py` is **self-audit only** and MUST NOT be reported as independent Codex verification.
- Sample size is $N = 6$ independent world roots per family ($36$ total); exploratory two-sided Wilcoxon $p$-values (min $p = 0.03125$) do NOT survive Holm-Bonferroni correction across all family $\times$ rival contrasts.
- Safety upper bounds at $N = 6$: even $0/6$ false sharing (`W5_C`) or $0/6$ false revision (`W5_F`) yields a one-sided 95% Clopper-Pearson upper bound of `39.3%` (far above a 10% or 5% confirmatory safety bar).
- Core did NOT invent new mathematical operators or scientific principles (Capability Level 2–3 empirical relational structure selection/revision inside human-specified generic operator families; NOT Level 4).
