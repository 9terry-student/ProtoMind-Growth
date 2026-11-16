# H-V011-REGIME-CHANGEPOINT-ARCH: Formal Design & Experimental Protocol (`WAIT_AUTHORITY`)

- **Hypothesis ID**: `H-V011-REGIME-CHANGEPOINT-ARCH`
- **Parent Hypotheses**: `H02-EVENT-SUMMARY` (Cycle 1), `H03-REGIME-INTERFERENCE` (Cycle 2), `H01-H05-H06-SUPPORT-PLANNING` (Cycle 3), `H-V011-CHANGEPOINT-PREREQ` (Cycle 4 — `FALSIFIED` for global bottom-75% trimmed AR-RLS CUSUM)
- **Baseline Commit (Frozen Reference)**: `a5c971381e0a0c7b96fd01cae72beb06d9ac5efa` (`track_b_v101`)
- **Status**: **`WAIT_AUTHORITY` — DO NOT EXECUTE TRAINING OR EVALUATION UNTIL EXPLICIT USER APPROVAL**

---

## 1. Empirical Motivation from Antigravity Cycles 1–4

1. **Cycle 1 (`v101_event_summary_v1` / Deterministic Verified)**: Across 50 frozen v0.10.1 runs (1,544 gate attempts), `growth` runs achieved **0/9** eligible task successes (`92.8%` rejected at hinge fit due to `spec=None`; 34 approvals were re-approvals of `old` relations only).
2. **Cycle 2 (`v101_regime_interference_v1` / Deterministic Verified)**: Mixing inactive and active phases (`fit` episodes `0..111` pooled) yielded **0/30** non-`old` relations passing `80%` slope fit (`median_pooled_abs_slope_rel_err = 0.763213`), whereas isolating each relation's active phase cleanly recovered **25/30** (`median_active_regime_abs_slope_rel_err = 0.008745`, `mean_active_regime_slope_ratio = 0.962911`).
3. **Cycle 3 (`v101_support_planning_v1` / Deterministic Verified)**: Even after active-phase isolation, downstream support starvation leaves `fit_reg_support_ok = 21/35`, `zero_active_fit_reg = 6`, `hold_reg_support_ok = 4/35`, and `mean_eligible_oracle_gap = 1.635495` (`0/9` learner vs `9/9` oracle on eligible plans).
4. **Cycle 4 (`v101_unlabeled_trace_diagnostic_v1` / LIVE Antigravity AI Subagent Verified, Strictly Falsified Predictor Instance)**: Testing a strictly zero-oracle causal AR-RLS predictor (`lam_seg=0.998`, `trim_frac=0.75`, `cusum_thresh=5.5`) on unlabeled `experience_s*.npz` trajectories yielded `predicted_changepoints_by_run = [[], [], [], [], [55]]`, **`F1 = 0.0` (`TP=0, FP=1, FN=25`)** at both `tolerance=3` and `tolerance=5`.
   - **Critical Design Constraint Learned from Cycle 4 Falsification**: Bottom-75% trimming (`trim_frac=0.75`) discards the upper 25% tail of step prediction errors—precisely where sparse condition-gated regime shifts occur (`zero_active_fit_reg=6`)—and linear `[1]+s_t` slow-RLS adaptation (`lam_seg=0.998`) + upward-only CUSUM misses error-decreasing or slice-localized transitions. Therefore, **v0.11 MUST NOT use trimmed global episode residual averages** for changepoint estimation.

---

## 2. Required Architectural Capabilities (Zero Oracle Context/Boundaries)

All six capabilities below MUST operate strictly on `(x0, action, next_obs, reward/cost)` observations without receiving ground-truth environment names, phase labels, oracle changepoint indices `(16, 48, 80, 112, 128)`, or oracle `BlindWorldSpec`:

1. **Observation-Driven Sparse-Tail & Conditional Changepoint Estimation**:
   - Compute causal per-action/local-Jacobian residual errors *without* lower-quantile trimming: track upper-tail surprise (`90th/95th` percentile, `top-25%` mean, or max conditional cell error), bidirectional two-window transition divergence (`||beta_right - beta_left||` and variance/MMD shift over sliding episode windows), and sparse slice anomaly scores across observation dimensions.
   - Maintain a soft regime-belief / sliding posterior weight $w_t(r)$ rather than brittle hard resets on stationary noise.
2. **Per-Context Relation Memory & Safe Reuse**:
   - Store candidate hinge/slope specs indexed by inferred latent regime / activation signature rather than overwriting a single pooled `fit` buffer (`grow_v101()`).
   - Enable reuse when a previously observed latent regime recurs (e.g., returning from `A/B/C` composition back to base dynamics).
3. **Relation Activation Condition Estimation (Zero-Oracle Precondition Discovery)**:
   - Infer empirical activation preconditions (state-region support predicate $\hat{g}(x) \in [0, 1]$) directly from high-surprise / upper-tail residual clusters so inactive phases are excluded from hinge slope regression before fitting `(th, c)`.
4. **Active Experience Collection (Uncertainty / Boundary Probing)**:
   - Replace passive random/greedy collection when candidate relations fail `fit_reg_support_ok` or `hold_reg_support_ok`: direct policy exploration toward boundary regions near candidate thresholds $\hat{th}$ and high epistemic uncertainty / underrepresented activation slices (addressing Cycle 3's `zero_active_fit_reg=6` and `hold_reg_support_ok=4/35`).
5. **Novel Compositional Relation Inference**:
   - Combine inferred per-context unary/binary relations (`A`, `B`, `C`, `B_mid`, `B_branch`, `D_conv`) during held-out multi-relation planning without exposing unseen compositional ground-truth graphs.
6. **Non-Forgetting Knowledge Preservation**:
   - Protect verified/approved relation specs (`old` and newly consolidated regime-gated relations) via immutable/EWC-style frozen slot anchors or replay buffers so switching regimes does not overwrite prior relation weights (`4/35` -> preserve existing `old` recall while adding `A/B/C`).

---

## 3. Gradient Ownership, Authority & Forbidden Operations

| Component | Trainable Parameters / Gradient Route | Authorized State Under Current Authority | Proposed v0.11 Authority (`WAIT_AUTHORITY`) |
| :--- | :--- | :--- | :--- |
| Frozen Sparse World Encoder (`model0.pt` / sparse net) | None (`torch.no_grad()` ONLY) | **READ-ONLY FROZEN** | **READ-ONLY FROZEN** (no encoder fine-tuning) |
| Policy / World Prediction Head (`sgd_head`) | Optimizer owns `sgd_head` ONLY | **NO_TRAINING (FROZEN)** | Gradient update on `sgd_head` + bounded gating parameters ONLY if explicitly authorized |
| Regime / Changepoint Estimator | Analytical / Bayesian online stats + discrete memory index | Read-only diagnostic replay ONLY | Analytical / local online statistics (no oracle backprop) |
| Relation Spec Fitter (`(th, c)`) | Piecewise hinge / conditional OLS inside inferred regime weights | **NO_TRAINING (READ-ONLY)** | Regime-weighted conditional OLS over collected learner buffers ONLY |

**Strictly Forbidden Operations (Always Blocked)**:
- Passing phase labels, true environment names (`old`, `A`, `B`, `C`, `ABC`), `true_th`, `true_c`, `BlindWorldSpec`, or episode boundaries `(16, 48, 80, 112, 128)` to any detector, planner, gate, or learner (`oracle_to_model = False`, `oracle_to_policy = False`).
- Modifying frozen `track_b_v101/` evaluation logic or `results/v101_confirmation/` artifacts.
- Reusing frozen v0.10.1 confirmation data or diagnostic seeds as blind confirmation evidence for v0.11.

---

## 4. Strictly Disjoint Data & Seed Separation Protocol

To guarantee zero overfitting / evaluation leakage:
1. **Explicitly Excluded from v0.11 Blind Evaluation (Contaminated by Prior Audits)**:
   - The 5 frozen v0.10.1 confirmation seeds (`docs/v101_confirmation_seeds.json`: `[63083277394004022, 7917379207594146228, 824433268663013618, 2911887205455775606, 5054589877160319998]`).
   - All 5 frozen growth `experience_s*.npz` traces and all 50 run logs under `results/v101_confirmation/` used in Antigravity Cycles 1–4.
2. **Pre-Authorization Step (CPU-Only Permitted Prerequisite)**:
   - Validate an improved tail-preserving / bidirectional / state-conditional causal detector (`v101_unlabeled_trace_diagnostic_v2`) against matched random & periodic controls + offline unsupervised upper bound on the existing frozen traces *solely as a detector ablation* before finalizing v0.11 hyperparameters.
3. **Post-Authorization Development Split (Only After User Approval)**:
   - Fresh disjoint development seeds generated *at approval time* with `secrets.randbits(63)` (`seed >= 10^12`), never touching the confirmation set.
4. **Post-Authorization Final Confirmation Split (Single-Shot Freeze)**:
   - Fresh unseen confirmation seed batch frozen via `confirmation_freeze.json` prior to single-shot blind execution (exact same P01–P17 freeze discipline as `v101_confirmation_freeze.json`), plus mandatory controls: `v101_growth` baseline, `no_gate`, `all_pairs`, `no_preserve`, `no_plan_use`, `no_active_probe`.

---

## 5. Preregistered Acceptance & Falsification Criteria

- **Falsifier**: Reject `H-V011-REGIME-CHANGEPOINT-ARCH` if on unseen frozen confirmation seeds:
  1. Unseen compositional task success remains `< 20%`, OR
  2. `all_pairs` / spurious false discovery exceeds `10%`, OR
  3. Existing `old` relation recall degrades below v0.10.1 baseline (`4/5`), OR
  4. Any oracle field or post-hoc tuning leaks into the confirmation run.
- **Success Target**: Full non-`old` relation recall `>= 75%` without losing `old` knowledge, `all_pairs` false discovery near `0%`, and unseen blind compositional task success `> 50%` verified independently by Adversarial Reviewer (`equivalent()` + gradient-ownership audit).
