# NOUS-JEPA — MIXDOG UNIFIED FOUNDATIONAL RESEARCH 001: RESEARCH PLAN

- **Study ID**: `NOUS-JEPA-MIXDOG-UNIFIED-001`
- **Date (KST)**: 2026-12-02
- **Lead**: Mixdog Research Team
- **Base Commit**: `a328e585aab18e0d5a87136f9a441777e2e7e6c4` (`research/nous-jepa-f015-learner-cell`)
- **Research Branch**: `research/nous-jepa-mixdog-unified-001`
- **Drive Archive**: `G:/내 드라이브/NOUS-JEPA/MIXDOG/UNIFIED_FOUNDATIONAL_RESEARCH_001/`
- **Authority Scope**: Independent mathematical research, architecture design, full core implementation, unit & closed-loop testing, and **non-gradient** empirical verification (0 optimizer steps; neural gradient path locked pending explicit user approval). No official confirmation, no protected seeds, no branch merge, no modification to prior workspaces.

## Pre-Registered Non-Gradient Experimental Studies (Phase IV-NG)

### Study M1 — Open-Ended Cumulative Learning Growth (`eval/worlds_growth.py`, seeds `995001–995200`)
- **H-M1-1 (Recurring Novel Laws — Meta-Subspace Acceleration)**: In an open stream of genuinely novel laws $\psi_1, \dots, \psi_{24} \in \mathbb{R}^{16}$ drawn from an unknown $r=3$ meta-subspace, `NOUS-OPERA` (`MetaSubspaceLearner`) reduces few-shot ($n=1$) excess risk strictly monotonically across eras (late minus early < 0) and beats both `FreshDirect` and `FlatPhiMixture` (LCN-1-style Level-1 reuse).
- **H-M1-2 (Zero Forced Growth under 3x Miscalibrated J)**: In a structureless isotropic world $\psi_m \sim \mathcal{N}(0, \tau^2 I)$ where per-law reported $J^{-1}$ understates one direction by $\kappa = 3.1\times$ (`math-adversary` counterexample), naive `UncalibratedEB` triggers false meta-rank growth while `NOUS-OPERA` split-cross-covariance + permutation floor + post-birth e-process keeps false admission $\le 0.05$.
- **H-M1-3 (Safe Non-Transfer on Orthogonal Novel Law)**: When an out-of-subspace orthogonal novel law arrives after meta-subspace convergence, `NOUS-OPERA`'s Slab-Plus-Subspace BMA avoids catastrophic shrinkage and stays non-inferior to `FreshDirect` (ratio $\le 1.15$).
- **H-M1-4 (Compositional Depth-2 Vocabulary Escape & Optimization Separation)**: `CompositionalLibrary` promotes true depth-2 operators only on post-birth e-process evidence after joint-refit residual verification, keeping false promotion in closed-form-expressible controls at 0.

### Study M2 — Falsification, Compensation & Poison Defense (`eval/worlds_falsify.py`, seeds `995201–995400`)
- **H-M2-1 (Explosive Poison — Zero Healthy Eviction)**: Under an explosive poisoned message ($\text{std} \gg \text{healthy}$), `SinglePassCF` (HFC-style) wrongly evicts healthy cells while `JointPoisonDefender` evicts 100% of poisons and 0% of healthy cells.
- **H-M2-2 (Stealthy Compensating Pair $(+\delta, -\delta)$)**: On `math-adversary`'s exact compensating pair ($n_j=2000$ observes $a+b$, $n_k=n_\ell=20$ observe $a, b$), greedy single-removal misses both poisons while `JointPoisonDefender` (joint own-data discrepancy + generalized-eigenvector group localization) detects and removes the compensating pair.
- **H-M2-3 (Time-Uniform LIL & Covariate-Shift Immunity)**: Under 200 sequential checks on a true law and under misspecified covariate shift ($x \sim \mathcal{N}(0,1) \to \mathcal{N}(0, 1.5^2)$), fixed-$z$ Mahalanobis falsifies at high rate while `ThreeZonePredictiveGate` on shared probes keeps false falsification $\le 0.05$.

### Study M3 — Functional Identity, FOM-v2 Cooperation & Identifiability Inquiry (`eval/worlds_fom_id.py`, seeds `995401–995600`)
- **H-M3-1 (GL Coordinate Invariance — ContraMamba M8a)**: Under random ill-conditioned $S \in GL(d)$, raw parameter/CKA metrics break while `FunctionalOperator` probe signatures stay invariant (distance $< 10^{-10}$).
- **H-M3-2 (Non-Quadratic Likelihood-Site vs Prior Removal & Arbitrary-$k$ Split-CI)**: On `math-adversary`'s Poisson non-quadratic problem, naive prior subtraction overstates precision $2.2\times$ whereas FOM-v2 likelihood-site matches exact Bayes/Laplace; `fuse_messages` handles $k=5$ dependent senders via Split-CI without dropping senders 4–5.
- **H-M3-3 (Sign-Flip Safe Child Specialization)**: When child operator is $-f_{\text{parent}}$, additive parent anchoring degrades sharply whereas `SignInvariantChildPrior` preserves full transfer.
- **H-M3-4 (Identifiability-Certified Inquiry)**: Under unidentifiable action menu `{obs, do_u}`, `IdentifiabilityInquiry` emits `DEFER_IMPRECISE` (0% false tie, 0% forced `partial`) and identifies the missing intervention; under identifiable menu, achieves 0% common-driver false ties.

### Study M4 — Unified NOUS-OPERA Closed-Loop Integration (`tests/test_closed_loop.py` & `run_nongrad_suite.py`, seeds `995601–995800`)
- End-to-end closed cycle (observe → grounded dual representation → operator discovery → FOM-v2 exchange → Level-2 meta-growth → falsification/revision → inquiry → P17 audit trace) verified with 0 gradient steps, P0 strict import boundary PASS, and locked `GradientLockedNeuralJEPA` guard verified.
