# FTISL v2 Minimal Specification (Q7–Q8, Kill-Gates K1–K3 Only)

- **Scope**: Zero-gradient extension of LC2 for Q7 (knowledge use in new situations) and Q8 (evidence-driven structure revision), strictly scoped to **kill-gates K1–K3**. **C2 (Type 2(a) gauge breaking by a new action) and K4/R4 ($d_z=1\to 2$ lift) are explicitly excluded.**
- **Gradient lock**: 0 `optimizer.step`, 0 backward passes, 0 GPU, 0 paid API.
- **Provenance**: `HUMAN_SPECIFIED_PRIOR` = $(M,H,\mathcal{F},\mathcal{U})$ factorization, DPR-E2/E1 linear estimators, $W_{\text{obs}}$ gate metric, IUT sign-flip rule, per-step Huber loss $\ell^{(H)}$, Hall skewness-adjusted UCB, R1/R2/R3 hypothesis classes, split ratios, $\alpha$, $\tau_{\text{struct}}^{(H)}$, beam/MITM planner. `CORE_GENERATED` = fitted $(M,H,\mathcal{F})$, identifiability verdicts, gate decisions, localized $A_{\text{break}}$, synthesized spline functions $r_a(z)$, plans/abstentions. **Level reached**: Level 1–2 (selection + parameters) for group transfer & R2; Level 3 (new functions) for non-affine new-action & R1/R3 operator synthesis. **Not Level 4 or 5.**
- **Information boundary**: Evaluator states $u, s, \nu, \text{echo}$, world labels, and generators never reach the learner or gate.

---

## 1. Model Artifact & Splits

A learned world artifact is $\mathcal{K} = (M, H, \mathcal{F}, \mathcal{U})$:
- $M: \mathbb{R}^d \to \mathbb{R}$: scalar sensory purifier (B2 in parent; linear DPR-E2 or DPR-E1 in sensory-changed child).
- $H$: monotone cubic B-spline chart $h_\theta$ ($h' = e^{\rho_\theta} > 0$, linear extrapolation beyond knots).
- $\mathcal{F} = \{f_a\}_{a \in A}$: composable 1D latent operators ($\mathrm{Aff}^+(1)$ default; revised to R1, R2, or R3 upon Q8 rejection).
- $\mathcal{U}$: observable metadata — parent `trans_ok` flag, structure verdict, and $D_{\text{select}}$-calibrated rollout error quantiles $\hat{q}_{1-\alpha}(k)$ in measurement units.

**Non-reused episode splits**:
- **Q7 adaptation ($N_{\text{adapt}}$ episodes)**: disjoint 3-way split $D_{\text{recal}} / D_{\text{sel}} / D_{\text{gate}}$ (e.g., $40\% / 20\% / 40\%$ for $N_{\text{adapt}}\ge 30$; fixed $n_{\text{gate}} \in \{12, 24, 36\}$ as registered). `D_recal` fits DPR, spline $h_{\text{new}}$, $W_{\text{obs}}$, readouts, and `Scratch`; `D_sel` selects $\lambda$, candidate variant, and best source; `D_gate` is untouched until the single final C4 gate test.
- **Q8 revision ($N=240$ episodes)**: disjoint 4-way split $D_{\text{train}}(120) / D_{\text{select}}(48) / D_{\text{cert1}}(36) / D_{\text{cert2}}(36)$. `D_cert1` runs the C5 structure trigger; `D_cert2` certifies any revised candidate against base $\mathrm{Aff}^+(1)$.

---

## 2. Q7 Specification: Corrected DPR (C1), New Action, Composition & Planning

### 2.1 Echo-Annihilating Linear DPR (C1 — Revised)

**Model & Assumptions (Explicit)**:
- A1 (Deterministic 1D latent affine parent): $z_{e,t} = \Gamma_{e,t} z_{e,0} + \Delta_{e,t}$ with known parent $\mathcal{F} = \{(\gamma_a, \delta_a)\}_{a\in A}$, action indices aligned across lifetimes, horizon $T \ge 3$.
- A2 (Linear sensory map with additive lag-1 echo): Standardized raw observation $\tilde{x}_{e,t} \in \mathbb{R}^d$ satisfies $w^{*\top}\tilde{x}_{e,t} = z_{e,t} + w^{*\top}\eta(a_{e,t-1}) - b^* + \text{nuis}_{e,t} + \varepsilon_{e,t}$, where $\eta(a)$ is a lag-1 action echo and autonomous nuisances are independent of actions.
- **Nonlinear $\Psi$ is disallowed inside DPR**: nonlinear feature expansions (e.g., quadratic/RBF) create state–echo cross terms $z \cdot \eta(a_{t-1})$ that break additive echo annihilation.

**Formulation on $t \in \{1, \dots, T\}$ (dropping $t=0$)**:
Dropping $t=0$ simultaneously (i) excludes the unobserved $a_{e,-1}$ echo during fitting, and (ii) makes the lag-1 action indicator $E_{e,t,a} = \mathbb{I}[a_{e,t-1}=a]$ satisfy $\sum_{a} E_{e,t,a} = 1$ identically, absorbing the intercept $b\mathbf{1}$ cleanly into $E\beta$ with **zero dummy trap**.

Let $P_{\Gamma_e}^\perp v = v - \frac{v^\top \Gamma_e}{\|\Gamma_e\|_2^2}\Gamma_e$ on $t=1,\dots,T$, and define:
$$\mathbf{y} = P_{\Gamma}^\perp \mathbf{\Delta} \in \mathbb{R}^{NT}, \qquad X = P_{\Gamma}^\perp \tilde{\mathbf{x}} \in \mathbb{R}^{NT\times d}, \qquad U = P_{\Gamma}^\perp E \in \mathbb{R}^{NT\times |A|}.$$
Let $Q_U$ be an orthonormal basis of $\operatorname{col}(U)$ (SVD tolerance $10^{-10}\sigma_{\max}$), and set $\tilde{\mathbf{y}} = (I - Q_U Q_U^\top)\mathbf{y}$, $\tilde{X} = (I - Q_U Q_U^\top)X$.

**Theorem 1 (Corrected DPR Identifiability — C1a)**:
Under A1–A2 (zero noise/nuisance limit), $w^*$ is uniquely identified by minimizing $\|\tilde{X}w - \tilde{\mathbf{y}}\|_2^2$ **if and only if**:
1. *Target non-degeneracy*: there exists no $(b,\beta)$ such that $\Delta_e - b\mathbf{1} - E_e\beta \in \operatorname{span}(\Gamma_e)$ for all episodes $e$, i.e. $\tilde{\mathbf{y}} \ne \mathbf{0}$. (For affine $\mathcal{F}$, this fails identically on **common-fixed-point** families $f_a(z)=\gamma_a z + (1-\gamma_a)z^*$ because $\Delta_e = z^*(\mathbf{1}-\Gamma_e) \in \operatorname{span}(\Gamma_e, \mathbf{1}) \implies \tilde{\mathbf{y}} = \mathbf{0}$.)
2. *Residualized sensory excitation*: $\tilde{X}$ has full column rank along the controllable subspace and $\operatorname{Var}(\tilde{X}w^*) > 0$.

*Proof sketch*: By FWL, $\min_{w,\beta}\|Xw + U\beta - \mathbf{y}\|_2^2 = \min_w \|\tilde{X}w - \tilde{\mathbf{y}}\|_2^2$. If $\tilde{\mathbf{y}}=\mathbf{0}$, then $w=0$ achieves zero loss. Conversely, if $\tilde{\mathbf{y}} = \tilde{X}w^* \ne \mathbf{0}$ and $\tilde{X}^\top\tilde{X}$ is non-singular on the span of $w^*$, $w^*$ is the unique minimizer. $\square$

**Observable Identifiability & Gauge Checks (Mandatory Gate before Fitting)**:
Compute on $D_{\text{recal}}$:
$$\rho_{\text{target}} = \frac{\|\tilde{\mathbf{y}}\|_2^2}{\|\mathbf{y}\|_2^2}, \qquad v_{\text{target}} = \frac{1}{NT}\|\tilde{\mathbf{y}}\|_2^2, \qquad \rho_{\text{const}} = \frac{1}{NT}\|P_{\Gamma}^\perp \mathbf{1}\|_2^2.$$
1. **Abstain (`DPR_UNIDENTIFIED`)** if $\rho_{\text{target}} \le 0.05$ or $v_{\text{target}} \le 10^{-4}$ (catches common fixed point where $\rho_{\text{target}} = 0$ identically) or $\sigma_{\min}(\tilde{X}^\top\tilde{X}/(NT)) \le 10^{-8}$.
2. **Gauge-Restricted Mode (`GAUGE_RESTRICTED`)** if parent `trans_ok != False` OR $\rho_{\text{const}} \le 10^{-3}$:
   - In this regime (which includes **commensurate translations** $\delta_a \in \delta_0\mathbb{Z}$), (a) per-episode static offsets are annihilated by $P_\Gamma^\perp$, and (b) any $\delta_0$-periodic nonlinear wiggle $p(u)$ satisfies $p(u_{e,t})-p(u_{e,0})=0$ identically, making nonlinear/spline readouts unidentifiable.
   - Therefore, **1-D spline refinement $h_{\text{new}}$ is forbidden** in `GAUGE_RESTRICTED` mode, and claims are restricted strictly to gauge-invariant predictive accuracy.

**Echo Removal at Encoding Time (C1b — Primary E2 & Fallback E1)**:
Because FWL alone allows $\hat{w}^\top\tilde{x}_t$ to carry echo while $\hat{\beta}_{a_{t-1}}$ cancels it in training (and $\hat{\beta}_a$ also absorbs $(1-\text{att})\delta_a$ under EIV attenuation), two explicit mechanisms are specified:
- **Primary — DPR-E2 (Echo-Nullspace Penalized Linear DPR)**: Under Theorem 1 ($\tilde{\mathbf{y}}\ne\mathbf{0}$), $[\mathbf{y}, U]$ separates $\Delta$ from $E$. Regress $X$ on $[\mathbf{y}, U]$ to estimate $\hat{H}_{\text{echo}} \in \mathbb{R}^{|A|\times d}$ and centered $\hat{H}_{\text{cent}} = \hat{H}_{\text{echo}} - \bar{\hat{h}}$. Solve:
  $$\hat{w} = \bigl(\tilde{X}^\top\tilde{X} + \alpha_e NT \hat{H}_{\text{cent}}^\top \hat{H}_{\text{cent}} + \lambda NT I_d\bigr)^{-1}\tilde{X}^\top \tilde{\mathbf{y}}, \qquad \hat{\beta} = U^+(\mathbf{y} - X\hat{w}), \quad \bar{\hat{\beta}} = \frac{1}{|A|}\sum_a \hat{\beta}_a,$$
  with $\alpha_e = 50$ fixed and $\lambda \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}\}$ selected on $D_{\text{sel}}$.
  - *Deployed encoder (uniform for $t=0$ and $t\ge 1$)*: $m(x_t) = \hat{w}^\top \tilde{x}_t + \bar{\hat{\beta}}$.
  - *Rationale (verified on dev seeds `2303117–2303119`)*: Drives echo spread to `0.0005` ($\sigma=0.01$) and `0.0019` ($\sigma=0.08$) **even at $t=0$** when $a_{-1}$ is unknown, and avoids re-injecting the $(1-\text{att})\delta_a$ term absorbed by $\hat{\beta}_a$ at high noise.
- **Comparison Arm — DPR-E1 (Explicit $\hat{\beta}_{a_{t-1}}$ Subtraction)**: $\alpha_e = 0$; deployed encoder is $m(x_t, a_{t-1}) = \hat{w}^\top \tilde{x}_t + \hat{\beta}_{a_{t-1}}$ for $t\ge 1$. At $t=0$ ($a_{-1}$ unknown): single-point rollout uses $m_0(x_0) = \hat{w}^\top \tilde{x}_0 + \bar{\hat{\beta}}$ (carrying explicit echo variance $\operatorname{Var}_a(\hat{w}^\top\eta(a))$); multi-step $\zeta_0$ inference excludes $t=0$.

**1-D Monotone Spline Refinement $h_{\text{new}}$**:
Applied **only** when (a) not in `GAUGE_RESTRICTED` mode, (b) **Assumption A3 (Monotonicity)**: the linear readout $m(x)$ is strictly monotone in true $z$ on the visited domain, and (c) the refined model passes the C4 gate on $D_{\text{gate}}$. Fits a 4-interior-knot `CocycleChart` + affine scale/shift $(s_h, b_h)$ to $m(x)$ with **fixed** $\mathcal{F}$ via sparse-Jacobian TRF (`max_nfev=40`).

**Open Risks (C1c — Measured Directly, Never Claimed Away)**:
1. *Static-offset nuisance leak*: When $\gamma_a \approx 1$, $\rho_{\text{const}}$ is small ($\approx 0.02$), so per-episode static offsets $\nu_{e,0,2}$ are weakly penalized (measured residual `corr(m, nu_2)` = `0.67` for E2, `0.93` for E1 at $\sigma=0.01$; `0.38–0.98` at $\sigma=0.08$). K1 measures this explicitly via `resid_corr_nu2` and `eval_ood` ($\nu_2$ shift $+1.5$, scale $2\times$).
2. *Errors-in-variables (EIV) scale attenuation*: Because noisy $\tilde{X}$ sits on the regressor side, $\hat{w}$ suffers non-vanishing $O(\sigma^2)$ attenuation (measured `slope_on_u = 0.67` for E2, `0.74` for E1 at $\sigma=0.08$). K1 measures attenuation explicitly at $\sigma=0.01$ and $\sigma=0.08$ across $N_{\text{adapt}}$.

### 2.2 New Action, Unseen Composition & Reachability Planning
- **New action $a_{\text{new}}$** (fixed sensor $(M, H)$): Fit $f_{\text{new}}(z) = \gamma z + \delta + r(z)$ by measurement-space trajectory LS, where $r(z)$ is a regularized natural cubic B-spline (linear extrapolation, 4 interior knots; ridge $\lambda_r \in \{\infty\text{ [affine]}, 10^{-1}, 10^{-2}, 10^{-3}\}$ selected on $D_{\text{sel}}^{\text{new}}$). (C2 gauge-breaking on Type 2(a) is dropped; Type 2(a) claims remain predictive-only.)
- **Unseen composition**: Zero-shot latent composition $f_{w_k}\circ\dots\circ f_{w_1}$ (exact by conjugacy $(h^{-1}\circ f_b\circ h)\circ(h^{-1}\circ f_a\circ h)=h^{-1}\circ(f_b\circ f_a)\circ h$).
- **Hard planning ($L=5$) + unreachability**: Deterministic beam/MITM search in latent space minimizing $|h^{-1}(f_w(z_0)) - m(x_g)|$; emit `UNREACHABLE` when the minimum discrepancy exceeds the $D_{\text{select}}$-calibrated $(1-\alpha)$ $L$-step rollout quantile $\hat{q}_{1-\alpha}(L)$.

---

## 3. C4 Specification: Model-Independent Observation-Space Gate (IUT)

### 3.1 Fixed, Model-Independent Loss Space
Computed **once** on $D_{\text{recal}}$ from raw $(\tilde{x}, a)$ alone (**zero dependence on any transferred model**):
1. Standardize raw observations $\tilde{x} = (x - \mu_{\text{rec}})/\sigma_{\text{rec}} \in \mathbb{R}^d$.
2. Compute 1-step ridge residual covariances in $\mathbb{R}^d$ (`ridge = 0.05`): $S_{\text{null}}$ (predict $\tilde{x}_{t+1}$ from $\tilde{x}_t$), $S_{\text{ns}}$ (from $a_t$ alone), $S_{\text{act}}$ (per-action linear from $\tilde{x}_t$), and Anderson–Duffin parallel sum $S_{\text{cp}} = S_{\text{null}} : S_{\text{ns}}$.
3. Define the fixed PSD controllable-subspace metric:
   $$W_{\text{obs}} := \frac{(S_{\text{cp}} - S_{\text{act}})_+}{\operatorname{tr}\!\bigl((S_{\text{cp}} - S_{\text{act}})_+\bigr)} \succeq 0.$$
   *Assumption A4*: The controllable state has nonzero linear 1-step controllable variance in raw $x$ ($\operatorname{tr}((S_{\text{cp}} - S_{\text{act}})_+) > 10^{-3}$); otherwise emit `GATE_METRIC_DEGENERATE` and abstain.
   *Property*: $W_{\text{obs}}$ assigns near-zero weight to autonomous nuisances ($\nu_0,\nu_1,\nu_2$: $S_{\text{null}}\approx 0$), lag-1 echo ($S_{\text{ns}}\approx 0$), and stochastic unpredictable noise ($\nu_3$: $S_{\text{act}}\approx S_{\text{null}} \ge S_{\text{cp}}$).

### 3.2 Candidate Readouts & Downstream-Horizon Per-Episode Loss
All models predict $\tilde{x}_{e,k} \in \mathbb{R}^d$ at the **downstream horizon $k$** ($k=5$), with all parameters fit strictly on $D_{\text{recal}}$ and scored on **disjoint** $D_{\text{gate}}$ ($n_g = |D_{\text{gate}}|$):
$$\ell_e(c) := \bigl(\tilde{x}_{e,k} - \hat{x}_{e,k}^{(c)}\bigr)^\top W_{\text{obs}} \bigl(\tilde{x}_{e,k} - \hat{x}_{e,k}^{(c)}\bigr).$$
- **Candidate $c \in \{\text{transfer}_1, \dots, \text{transfer}_K, \text{scratch}\}$**: Fixed bounded 1D readout $\phi(\hat{z}_{e,k}^{(c)}) = [\tanh(u), \tanh(u-1), \tanh(u+1), \operatorname{clip}(u,-3.5,3.5), 1]$ ($u = (\hat{z}-\bar{z})/\hat{s}_z$, ridge `2.0`) predicting $\tilde{x}_{e,k}$ from $\hat{z}_{e,k}^{(c)}$ alone (no $\tilde{x}_{e,0}$ or $a_{0:k-1}$ pass-through, blocking the $\nu_2 + \Delta_k$ hybrid cheat).
- **`null`**: Ridge regression of $\tilde{x}_{e,k}$ on $\tilde{x}_{e,0}$ (`ridge = 10.0`).
- **`no_state`**: Ridge regression of $\tilde{x}_{e,k}$ on full positional action sequence one-hots $E(a_{e,0:k-1})$ (`ridge = 5.0`).

### 3.3 Intersection–Union Test, Multiplicity, Power Cost & Conjugacy Limit
For each of $K$ candidate sources $c_1, \dots, c_K$, let $\alpha_K = \alpha / K$ ($\alpha = 0.05$, Bonferroni across candidate sources; **no** Bonferroni across the 3 IUT components by Berger 1982). Define registered margins $\eta_{\text{ctrl}} = 0.05$ ($\ge 5\%$ loss reduction vs `null` and `no_state`) and $\eta_{\text{scr}} = 0.0$ (strictly better than `scratch` when `scratch` is available):
$$d_e^{(b)}(c) = (1 - \eta_b)\,\ell_e(b) - \ell_e(c), \qquad b \in \{\text{null},\, \text{no\_state},\, \text{scratch}\}.$$
- **Small-$n$ valid one-sided test**: Exact paired sign-flip randomization test ($B = 4999$ permutations, fixed seed) for $H_0^{(b)}: \mathbb{E}[d_e^{(b)}] \le 0$ vs $H_1^{(b)}: \mathbb{E}[d_e^{(b)}] > 0$ (valid at small $n_g$ under null symmetry; as a secondary sensitivity check, verify against the Maurer–Pontil Empirical Bernstein bound on bounded $\tilde{x}$).
- **Acceptance rule**: Candidate $c$ passes iff $p_{\text{null}} < \alpha_K \;\land\; p_{\text{no\_state}} < \alpha_K \;\land\; (\text{scratch unavailable} \lor p_{\text{scratch}} < \alpha_K)$. If multiple candidates pass, pick the one with lowest mean loss on $D_{\text{sel}}$ (chosen before peeking at $D_{\text{gate}}$, or Bonferroni-adjusted $K$ if all $K$ are tested on $D_{\text{gate}}$). Otherwise fall back to `scratch` (or `ABSTAIN` if `scratch` is unavailable).

**Explicit Power Cost (Exact One-Sided Paired $t$, $\alpha_K = 0.05/K$, verified numerically)**:

| $n_{\text{gate}}$ | $K=1$ (80% / 90% pwr) | $K=2$ (80% / 90% pwr) | $K=3$ (80% / 90% pwr) |
|---|---|---|---|
| 12 | 0.77 / 0.90 sd | 0.89 / 1.03 sd | 0.96 / 1.10 sd |
| 18 | 0.61 / 0.72 sd | 0.70 / 0.81 sd | 0.75 / 0.86 sd |
| 24 | 0.52 / 0.62 sd | 0.60 / 0.69 sd | 0.64 / 0.73 sd |
| 36 | 0.42 / 0.50 sd | **0.48 / 0.56 sd** | **0.51 / 0.59 sd** |

*(Sign-flip has $\approx$ identical MDE; Empirical Bernstein is strictly wider. At $n_g=36$, $K\ge 2$ or 90% power requires effect sizes $\ge 0.48\text{--}0.59$ sd; at $n_g=12$ it requires $\ge 0.77\text{--}1.10$ sd.)*

**Fundamental Conjugacy Boundary (Theorem / Scope Limit)**:
No predictive gate in observation or latent space can distinguish two conjugate or near-conjugate dynamical worlds (identical trajectories in $x$). Passing the C4 gate therefore licenses **only conjugacy invariants and predictive transfer**; chart geometry and affine slope intervals **must be re-checked/re-certified** in the new world.

---

## 4. Q8 Specification: Huberized Trigger (C5), $\mathrm{PSL}(2,\mathbb{R})$ (C3), and R1–R3

### 4.1 Per-Step Huberized Mean Trigger (C5 — Revised)
Fix $\hat{\sigma}_m^2 = \widehat{\mathrm{Var}}(m_{\text{train}})$ and Huber threshold $\kappa_H = 1.5\hat{\sigma}_m$ strictly on $D_{\text{train}}$. Define the normalized per-step Huberized trajectory loss for any model $f$ on episode $e \in D_{\text{cert1}}$:
$$\ell_e^{(H)}(f) := \frac{1}{(T+1)\hat{\sigma}_m^2}\sum_{t=0}^T 2\rho_{\kappa_H}\!\bigl(h^{-1}(z_{e,t}(f)) - m_{e,t}\bigr), \qquad 2\rho_\kappa(r) = \begin{cases} r^2 & |r| \le \kappa, \\ 2\kappa|r| - \kappa^2 & |r| > \kappa. \end{cases}$$
- **Exact mean estimand**: $\mu_{\Delta,j}^{(H)} = \mathbb{E}[\Delta_{e,j}^{(H)}]$ where $\Delta_{e,j}^{(H)} = \ell_e^{(H)}(f_{\text{aff}}) - \ell_e^{(H)}(f_{\text{alt},j})$ across $M_{\text{alt}} = |A| + 1$ alternatives ($|A|$ single-action regularized spline alternatives + 1 warm-started pole-safe $\mathrm{PSL}(2,\mathbb{R})$ alternative). Inside $|r|\le 1.5\hat{\sigma}_m$, $\ell_e^{(H)}$ equals exact normalized MSE; outside, linear tails bound pole/outlier variance without changing the mean functional.
- **Re-registered tolerance**: $\tau_{\text{struct}}^{(H)} = 10^{-4}$ in normalized Huberized units ($\text{Var}(m_{\text{train}})$ quadratic core).
- **Decision rule on $D_{\text{cert1}}$ ($n_1=36$, Bonferroni $\alpha_{\text{alt}} = 0.05 / M_{\text{alt}}$)**:
  - `STRUCTURE_REJECTED`: $\exists j$ whose one-sided paired sign-flip test rejects $H_0: \mu_{\Delta,j}^{(H)} \le \tau_{\text{struct}}^{(H)}$ at $\alpha_{\text{alt}}$ (AND paired-$t$ LCB $> \tau_{\text{struct}}^{(H)}$).
  - `STRUCTURE_WITHIN_TOLERANCE_IN_CLASS`: $\forall j$, **Hall's (1992) monotone cubic skewness-adjusted UCB** (floored at $t_{1-\alpha_{\text{alt}},n_1-1}\widehat{SE}$) satisfies $\text{UCB}_{\text{Hall},j} \le \tau_{\text{struct}}^{(H)}$.
  - `STRUCTURE_INCONCLUSIVE`: otherwise.
- **Explicit Bahadur–Savage Rarity Limit**: Even with Hall's $O(n^{-1})$ skewness correction (verified coverage `0.92–0.95` on 15–30% sparse exponential mixtures at $n=36$, vs `0.80–0.86` for naive $t$), **no** test at $n_1=36$ can certify $\mu_\Delta^{(H)} \le 10^{-4}$ against rare violations occurring on $< \ln(1/\alpha)/n_1 \approx 8.3\%$ of episodes. `WITHIN_TOLERANCE_IN_CLASS` explicitly excludes such rare spikes. (An optional upper-capped variant with exact Anderson–DKW UCB is provably $\ge 1-\alpha$ for all distributions but has floor $\approx 0.20\,B$, which cannot reach $10^{-4}$ at $n=36$.)

### 4.2 Revision Hypothesis Classes (R1–R3) & C3 Scope
Upon `STRUCTURE_REJECTED` on $D_{\text{cert1}}$, construct candidates on $D_{\text{train}}$, select by $D_{\text{select}}$ multi-step Huberized MSE, and certify strictly against base $\mathrm{Aff}^+(1)$ on **fresh** $D_{\text{cert2}}$ ($n_2=36$, one-sided sign-flip test at $\alpha=0.05$):
- **R1 (Localized Hybrid Natural-Spline Operator with Joint Chart Refit)**: Identify violating action subset $A_{\text{break}}$ via per-action $D_{\text{select}}$ 1-step residuals ($> 2\times$ median action MSE); **jointly refit** chart $h_\theta$, affine $(\gamma_a,\delta_a)$, and 4-knot linear-extrapolated cubic B-spline residuals $r_a(z)$ for $a\in A_{\text{break}}$ via sparse-Jacobian TRF (`max_nfev=80`). *(Verified: joint chart refit is mandatory; fixing the corrupted affine chart degrades k5/k8.)*
- **R2 ($\mathrm{PSL}(2,\mathbb{R})$ Hypothesis-Class Extension — C3 Revised)**:
  - **Status**: A 3-parameter-per-action rational **hypothesis-class extension** $f_a(z) = (\alpha_a z + \beta_a)/(\kappa_a z + 1)$ ($\alpha_a - \beta_a \kappa_a > 0$, warm-started from affine with pole-safe bound $|\kappa_a| \le 0.7 / z_{\max}$, sparse-Jacobian TRF `max_nfev=80`). **Not** claimed as "the next principled structure" in general.
  - **Theorem 2 (Conditional Lie Licensing)**: Lie's classification on $\mathbb{R}$ licenses $\mathrm{PSL}(2,\mathbb{R})$ **only under the explicit assumption** that every action is a flow $f_a = \exp(X_a)$ whose vector fields $\{X_a\}$ lie in a single finite-dimensional Lie algebra on $\mathbb{R}$. Without that flow-algebra assumption, R2 is an empirical rational class.
  - **Allowed claims under R2**: Gauge group is $\mathrm{PSL}(2,\mathbb{R})$ itself, which does **not** preserve affine slopes. Only $\mathrm{PSL}(2,\mathbb{R})$-conjugacy invariants may be claimed: **fixed-point multipliers** $f_a'(z^*)$ (or $\operatorname{tr}(M_a)^2/\det(M_a)$), **translation numbers / cross-ratios**, and **group/word relations**. Affine slopes are **never** claimed.
  - **Rejection semantics**: Rejecting $\mathrm{PSL}(2,\mathbb{R})$ **cannot identify its cause** (non-group 1D map, broken flow closure, pole in domain, measurement error, or $d_z > 1$).
- **R3 (Global Regularized Natural-Spline Operators)**: Joint chart + linear-extrapolated cubic B-spline operators for all actions (when $|A_{\text{break}}| > |A|/2$ and R2 fails to dominate on $D_{\text{select}}$).

---

## 5. Kill-Gates K1–K3 (Dev Seeds `2303156–2303199` Only)

All worlds sample fresh random generators per root (retiring `BASE_GENERATORS`). Stop immediately if any kill criterion fires.

### K1 — DPR Identifiability, Echo, Risks & C4 Gate (6 roots, ~0.015 CPU-h)
- **Worlds**:
  1. `S1_id`: Random non-commuting $\mathrm{Aff}^+(1)$, SOW-1 $\to$ SOW-2 ($\sigma=0.01$), $N_{\text{adapt}} \in \{30, 60, 120\}$.
  2. `S1_hi`: Same at $\sigma=0.08$ (measures EIV scale attenuation & static-offset leak).
  3. `S3_both_new` + $\mathcal{K}_{\text{wrong}}$ + $\mathcal{K}_{\text{rand}}$ (negative-transfer controls).
  4. **Counterexample 1 (`W_cfp`)**: Commuting scalings with common fixed point $z^*=-1.0$ (SOW-8-type).
  5. **Counterexample 2 (`W_comm_per`)**: Commensurate translations $\delta_a \in 0.25\mathbb{Z}$ + periodic sensor wiggle $0.20\sin(2\pi u / 0.25)$.
  6. Synthetic cheats fed directly to C4 gate: `nu_2`, `Delta_k`, `nu_2 + Delta_k`.
- **Pass Rules**:
  - `S1_id` ($N=60$, $n_g=24$): C4 gate passes $\ge 5/6$ roots; DPR-E2 achieves $\ge 2\times$ lower `eval_id` k5 NMSE than `Scratch_LC2` (at $N=30$, Scratch unavailable or $\ge 2\times$ worse); echo spread at $t=0$ is $< 0.02$ (E2) vs measured E1 baseline.
  - `W_cfp`: `DPR_UNIDENTIFIED` abstention on **6/6** roots ($\rho_{\text{target}} = 0$).
  - `W_comm_per`: `GAUGE_RESTRICTED` triggers on **6/6** roots (spline refinement blocked; zero chart/slope claim emitted).
  - `S3` / $\mathcal{K}_{\text{wrong}}$ / $\mathcal{K}_{\text{rand}}$ / 3 cheats: C4 gate false-acceptance rate $\le 1/18$ ($\approx 0.05$) overall and $0/18$ on cheats; gated `S3` within $1.15\times$ of `Scratch`.
  - **Mandatory Risk Report (no pass/fail hiding)**: Report exact `resid_corr_nu2`, `eval_ood` k5 degradation, and `slope_on_u` EIV attenuation at $\sigma=0.01$ and $\sigma=0.08$.
- **Kill Criterion**: Fails `S1_id` $\ge 2\times$ win, OR fails 6/6 abstention on `W_cfp`, OR emits spline/chart claims on `W_comm_per`, OR C4 false-acceptance $> 10\%$ on wrong-world/cheats.

### K2 — Few-Shot New Action, Unseen Composition & Hard Planning (6 roots, ~0.008 CPU-h)
- **Worlds**: Random non-commuting $\mathrm{Aff}^+(1)$ with (a) unseen random affine $a_{\text{new}}$ and unseen piecewise-kink $a_{\text{new}}$ ($n_{\text{new}} \in \{8, 16, 32\}$), (b) restricted-grammar training + forbidden-bigram & mixed-$a_{\text{new}}$ composition ($k=5$), (c) $L=5$ planning ($\text{tol}_u = 0.05$, 50% reachable requiring $a_{\text{new}}$, 50% provably unreachable).
- **Controls**: `Scratch_LC2`, `DirectKernel`, ungated $\mathcal{K}_{\text{wrong}}$, random planner.
- **Pass Rules**: At $n_{\text{new}}=16$, transfer beats `Scratch` and `DirectKernel` by $\ge 2\times$ on both affine and kink $a_{\text{new}}$ and forbidden bigrams; reachable $L=5$ success $\ge 0.75$ and unreachability AUROC $\ge 0.85$.
- **Kill Criterion**: Transfer fails $\ge 2\times$ reduction at $n_{\text{new}}=16$ OR unreachability AUROC $< 0.80$.

### K3 — C5 Huberized Trigger, R1 Joint Refit & Pole-Safe R2/R3 (6 roots, ~0.022 CPU-h)
- **Worlds**:
  1. `W0`: Random clean $\mathrm{Aff}^+(1)$ (identified & Type 2(a)).
  2. `W1`: 5 random affine + 1 piecewise-linear kink ($+0.65\max(0,u)-0.15$).
  3. `W2`: Random pole-safe $\mathrm{PSL}(2,\mathbb{R})$ Möbius world (all 6 actions $\kappa_a \ne 0$).
  4. `W3`: Global smooth non-group world (all 6 actions affine + localized Gaussian bump).
  5. `W_cfp` & `W_comm_per`: Verify no false revision on clean counterexamples (`W_cfp`, `W_comm_per` with linear sensor) and no false slope claims under R2.
- **Pass Rules**:
  - `W0` + clean `W_cfp`: false-revision rate $\le 1/12$ ($\le 10\%$).
  - `W1` & `W3`: C5 rejects $\ge 5/6$; R1 (joint chart refit) or R3 passes fresh $D_{\text{cert2}}$ and beats both `LC2_affine` and `LC2_tanh23` by $\ge 1.5\times$ on `eval_id` k5 and `eval_ood` k5.
  - `W2`: C5 rejects $\ge 5/6$ (fixing LC2's `INCONCLUSIVE`); warm-started pole-safe R2 beats `LC2_affine` and `LC2_tanh23` by $\ge 3\times$ on m-space k5 and rank-decoded $u$ k5, and emits **only** conjugacy invariants (zero slope claims).
  - Downstream check: Revised structures on `W1`–`W3` improve $L=5$ planning and unseen composition over base LC2.
- **Kill Criterion**: `W0` false-revision $> 10\%$, OR R1/R3 fails to beat `LC2_tanh23` on `W1`/`W3`, OR C5/R2 fails on `W2`.

---

## 6. Cost Estimate (Non-Gradient, Single-Thread, $\le 1.0$ CPU-h Remaining)

Measured unit costs (from bounded scratch runs `verify_c1_c5_v2.py` & `verify_c4_c5_fix.py`):
- `LC2` parent fit: `1.7–3.4 s` | `DPR-E2` fit + `W_obs` gate (4999 sign-flips): `~0.08 s` | `DPR-E2 + 1D spline`: `~0.25 s` | Sparse `R1_joint`: `0.50 s` | Sparse warm `R2`: `0.47 s` | `L=5` planning (40 trials): `< 0.02 s`.

| Stage | Seeds | Estimated CPU-h |
|---|---|---|
| K1–K3 Kill-Probes (6 roots each, sequential stop) | `2303156–2303199` | **0.045 CPU-h** |
| Preregistration calibration & dry-run (if K1–K3 pass) | `2303200–2303249` | **0.120 CPU-h** |
| Frozen Q7+Q8 DEV (16–20 roots, all worlds + controls + amortization) | `2303001–2303020` (reserved) | **0.520 CPU-h** |
| Independent math/code audit + contingency | `2309xxx` / reserve | **0.200 CPU-h** |
| **Total** | | **~0.885 CPU-h ($\le 1.0$ CPU-h)** |
