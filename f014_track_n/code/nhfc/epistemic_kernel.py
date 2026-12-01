"""NOUS-HFC-N (FOUNDATION-014 Track N) Core Module 1: Unified Exact Epistemic Kernel (HFC + LCN).

Pure CORE module (zero imports of worlds, evaluators, or experiment scripts).
Unifies HFC (Rev 2) and LCN (Opus PR003) exact non-neural mathematical primitives:
  1. Pullback Quotient Pseudometrics (Hilbert seminorm + unit-sphere pullback chordal metric)
  2. CellBeliefLedger (LCN Belief): strict separation of Borrowed Prior vs Lineage-Disjoint Own Evidence,
     plus Context Hierarchy (mu_C, Psi_C) and Same-Value vs Same-Cause Covariation BF (LCN Prop. 5').
  3. UnifiedFEM (Unified Functional-Epistemic Message): single mathematical interface carrying BOTH
     coordinate-free behavioral outputs (HFC FKP) AND local information-form likelihood messages (LCN).
  4. Joint-Likelihood Block Energy Solver (LCN Prop. 6): Schur-complement triangulation overcoming
     collinearity & exposing compensated poisoning!
  5. Exact Marginalized HSS-KSE-R1 (tau0=0 included) + Distribution-Free E-Processes (Affine Betting &
     Catoni) + Provenance-Aware Vovk-Wang (2021) Hybrid E-Merging + Counterfactual Forward Credit.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import math
import numpy as np


# =====================================================================
# 1. Pullback Quotient Pseudometrics (Theorem 1R)
# =====================================================================
def hilbert_seminorm(y1: np.ndarray, y2: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y1, float) - np.asarray(y2, float)) ** 2)))


def unit_chordal_metric(y1: np.ndarray, y2: np.ndarray, eps: float = 1e-10) -> float:
    a = np.asarray(y1, float).ravel()
    b = np.asarray(y2, float).ravel()
    na = max(float(np.sqrt(np.mean(a ** 2))), eps)
    nb = max(float(np.sqrt(np.mean(b ** 2))), eps)
    return float(np.sqrt(np.mean((a / na - b / nb) ** 2)))


def _logsumexp(arr: np.ndarray) -> float:
    a = np.asarray(arr, dtype=float)
    m = float(np.max(a))
    return m + math.log(float(np.sum(np.exp(a - m))))


# =====================================================================
# 2. LCN-Integrated CellBeliefLedger: Prior vs Own-Evidence & Context Hierarchy
# =====================================================================
@dataclass
class CellBeliefLedger:
    """Exact Laplace/information-form belief ledger strictly separating borrowed prior from own evidence.

    Inherits LCN (Opus PR003) principles:
      - Borrowed belief (from another cell/peer/life) enters ONLY as (prior_mu, prior_lam) with
        ZERO evidential weight! It NEVER enters `own_evidence` and NEVER masquerades as data.
      - Own evidence entries `(lineage_id, J, h)` are strictly lineage-disjoint (refuses double counting!).
      - Context-indexed statistics `context_stats[ctx]` allow zero-replay diagnosis of R1 (scope/context
        shift) vs R2 (global function error) vs R4 (borrowed transfer contamination), plus context
        hierarchy variance Psi_C for autonomous cell differentiation!
    """
    dim: int
    prior_mu: np.ndarray = field(default_factory=lambda: np.zeros(1))
    prior_lam: np.ndarray = field(default_factory=lambda: np.eye(1) * 1e-2)
    borrowed_prior: bool = False
    mu: np.ndarray = field(default_factory=lambda: np.zeros(1))
    lam: np.ndarray = field(default_factory=lambda: np.eye(1) * 1e-2)
    own_evidence: list[tuple[str, np.ndarray, np.ndarray]] = field(default_factory=list)
    lineages: set[str] = field(default_factory=set)
    context_stats: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.prior_mu = np.atleast_1d(np.asarray(self.prior_mu, float))
        self.prior_lam = np.atleast_2d(np.asarray(self.prior_lam, float))
        if self.prior_mu.shape[0] != self.dim:
            self.prior_mu = np.zeros(self.dim)
            self.prior_lam = np.eye(self.dim) * 1e-2
        self.mu = self.prior_mu.copy()
        self.lam = self.prior_lam.copy()

    def set_borrowed_prior(self, mu_borrowed: np.ndarray, lam_borrowed: np.ndarray) -> None:
        """Install borrowed belief strictly as prior (ZERO evidential weight in own_evidence!)."""
        self.prior_mu = np.atleast_1d(np.asarray(mu_borrowed, float)).copy()
        self.prior_lam = np.atleast_2d(np.asarray(lam_borrowed, float)).copy()
        self.borrowed_prior = True
        self._recompute_posterior()

    def strip_borrowed_prior(self, weak_lam: float = 1e-3) -> None:
        """Relaxation R4: discard contaminated borrowed prior while keeping all own evidence intact!"""
        self.prior_mu = np.zeros(self.dim)
        self.prior_lam = np.eye(self.dim) * weak_lam
        self.borrowed_prior = False
        self._recompute_posterior()

    def absorb_own_likelihood(
        self,
        est: np.ndarray,
        info_J: np.ndarray,
        lineage_id: str,
        context_id: str = "ctx_0",
    ) -> bool:
        """Absorb a local likelihood message (est, J) from OWN data; refuses lineage double-counting!"""
        if lineage_id in self.lineages:
            return False
        J = np.atleast_2d(np.asarray(info_J, float))
        est_v = np.atleast_1d(np.asarray(est, float))
        h = J @ est_v
        self.own_evidence.append((lineage_id, J, h))
        self.lineages.add(lineage_id)
        if context_id in self.context_stats:
            Jc, hc = self.context_stats[context_id]
            self.context_stats[context_id] = (Jc + J, hc + h)
        else:
            self.context_stats[context_id] = (J.copy(), h.copy())
        self._recompute_posterior()
        return True

    def _recompute_posterior(self) -> None:
        J_own = sum((e[1] for e in self.own_evidence), np.zeros((self.dim, self.dim)))
        h_own = sum((e[2] for e in self.own_evidence), np.zeros(self.dim))
        self.lam = self.prior_lam + J_own
        rhs = self.prior_lam @ self.prior_mu + h_own
        self.mu = np.linalg.solve(self.lam + 1e-9 * np.eye(self.dim), rhs)

    def own_estimate(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Posterior from OWN evidence ONLY (ignoring borrowed prior completely!)."""
        if not self.own_evidence:
            return None, None
        J = sum((e[1] for e in self.own_evidence), np.zeros((self.dim, self.dim)))
        h = sum((e[2] for e in self.own_evidence), np.zeros(self.dim))
        return np.linalg.solve(J + 1e-8 * np.eye(self.dim), h), J

    def context_hierarchy_spread(self) -> tuple[np.ndarray, float]:
        """Estimate context-level mean mu_C and between-context variance Psi_C across stored contexts.
        Psi_C ~ 0 => universal law; Psi_C > 0 => candidate for context-dependent cell differentiation!
        """
        if len(self.context_stats) < 2:
            return self.mu.copy(), 0.0
        ests = []
        within_vars = []
        for Jc, hc in self.context_stats.values():
            cov_c = np.linalg.inv(Jc + 1e-6 * np.eye(self.dim))
            ests.append(cov_c @ hc)
            within_vars.append(float(np.trace(cov_c) / self.dim))
        E = np.vstack(ests)
        mu_c = E.mean(axis=0)
        tot_var = float(np.mean(np.sum((E - mu_c[None, :]) ** 2, axis=1)) / self.dim)
        psi_hat = max(0.0, tot_var - float(np.mean(within_vars)))
        return mu_c, psi_hat


# =====================================================================
# 3. Same-Value vs Same-Cause Multi-Context Covariation BF (LCN Prop. 5')
# =====================================================================
def log_bf_same_cause_vs_coincidence(
    a_ests: list[float],
    a_vars: list[float],
    b_ests: list[float],
    b_vars: list[float],
    between_context_spread: float,
) -> float:
    """LCN Prop. 5': separates H_tie (a_c == b_c across contexts) from H_free (coincidental value match).
    Returns log BF(same_cause : coincidence). Strictly ~0 on a single matching context; grows linearly
    negative under H_free as contexts vary (Psi > 0)!
    """
    log_bf = 0.0
    psi = max(float(between_context_spread), 1e-8)
    for a, va, b, vb in zip(a_ests, a_vars, b_ests, b_vars):
        d = float(a - b)
        v0 = max(float(va + vb), 1e-10)
        v1 = v0 + 2.0 * psi
        log_bf += -0.5 * math.log(v0 / v1) - 0.5 * (d * d) / v0 + 0.5 * (d * d) / v1
    return float(log_bf)


# =====================================================================
# 4. Unified Functional-Epistemic Message (HFC FKP + LCN Local Likelihood)
# =====================================================================
@dataclass
class UnifiedFEM:
    """Single mathematical exchange interface uniting HFC FKP and LCN Local Likelihood Message!

    - Cross-architecture / cross-coordinate cells exchange `behavioral_outputs` + `support` + `cf_credit`
      strictly tagged `role = "BORROWED_PRIOR"` (zero evidential weight!).
    - Compatible cells sharing an algebraic/parameter factor exchange `info_J, info_h, lineage_ids`
      tagged `role = "OWN_LIKELIHOOD"` ONLY when lineage sets are strictly disjoint!
    """
    sender_id: str
    sender_kind: str
    role: str                                # "BORROWED_PRIOR" | "OWN_LIKELIHOOD"
    behavioral_outputs: np.ndarray           # Coordinate-free outputs on shared probe set P
    spectral_invariants: np.ndarray          # Coordinate-free eigenvalues / dynamics invariants
    support_center: np.ndarray
    support_radius: float
    cf_credit: float = 0.0
    info_J: np.ndarray | None = None         # Optional Laplace precision message
    info_h: np.ndarray | None = None         # Optional Laplace info-weighted estimate
    lineage_ids: set[str] = field(default_factory=set)
    comm_bytes: int = 0

    def compute_comm_bytes(self) -> int:
        n_floats = len(self.behavioral_outputs) + len(self.spectral_invariants) + len(self.support_center) + 2
        if self.info_J is not None:
            n_floats += self.info_J.size
        if self.info_h is not None:
            n_floats += self.info_h.size
        self.comm_bytes = int(8 * n_floats)
        return self.comm_bytes


# =====================================================================
# 5. Joint-Likelihood Block Solver (LCN Prop. 6: Schur-Complement Triangulation)
# =====================================================================
def solve_joint_likelihood_linear_cells(
    designs: list[np.ndarray],
    targets: list[np.ndarray],
    shared_cols: list[list[int]],
    ridge: float = 1e-4,
) -> dict:
    """Jointly optimize shared cell parameters `theta` and per-function nuisance parameters `eta_j`
    across M functions simultaneously (LCN Prop. 6), returning exact Schur-complement information on `theta`.

    Overcomes single-function collinearity (where individual fit + post-hoc pooling fails!) AND
    exposes compensated poisoning across co-participating functions!
    """
    M = len(designs)
    d_shared = len(shared_cols[0])
    nuis_dims = [designs[j].shape[1] - d_shared for j in range(M)]
    tot_dim = d_shared + sum(nuis_dims)

    # Assemble exact joint normal equations for [theta; eta_0; ...; eta_{M-1}]
    H = np.eye(tot_dim) * ridge
    g = np.zeros(tot_dim)
    offset = d_shared
    per_func_schur = []

    for j in range(M):
        Xj = np.asarray(designs[j], float)
        yj = np.asarray(targets[j], float).ravel()
        sh_idx = shared_cols[j]
        nu_idx = [c for c in range(Xj.shape[1]) if c not in sh_idx]
        Xs = Xj[:, sh_idx]
        Xn = Xj[:, nu_idx]
        nj = len(nu_idx)

        I_ss = Xs.T @ Xs
        I_sn = Xs.T @ Xn
        I_nn = Xn.T @ Xn + ridge * np.eye(nj)
        H[:d_shared, :d_shared] += I_ss
        H[:d_shared, offset : offset + nj] += I_sn
        H[offset : offset + nj, :d_shared] += I_sn.T
        H[offset : offset + nj, offset : offset + nj] += I_nn

        g[:d_shared] += Xs.T @ yj
        g[offset : offset + nj] += Xn.T @ yj

        # Schur complement information I_j^{theta|eta} for function j
        schur_j = I_ss - I_sn @ np.linalg.solve(I_nn, I_sn.T)
        per_func_schur.append(schur_j)
        offset += nj

    sol = np.linalg.solve(H, g)
    theta_joint = sol[:d_shared]
    etas = []
    offset = d_shared
    for nj in nuis_dims:
        etas.append(sol[offset : offset + nj])
        offset += nj

    total_schur = sum(per_func_schur, np.zeros((d_shared, d_shared)))
    return dict(
        theta_joint=theta_joint,
        nuisances=etas,
        schur_info_total=total_schur,
        schur_info_per_func=per_func_schur,
    )


# =====================================================================
# 6. Marginalized HSS-KSE-R1 (tau0=0), Valid E-Processes, Vovk-Wang & CF Credit
# =====================================================================
def fit_marginal_hss_subspace(
    X_base: np.ndarray,
    y: np.ndarray,
    cand_features: list[np.ndarray],
    alpha_0: float = 0.05,
    prior_weights: list[float] | None = None,
    tau0_grid: tuple[float, ...] = (0.0, 1e-2, 1e-1, 1.0, 10.0),
    g_grid: tuple[float, ...] = (1.0, 4.0, 16.0, 64.0),
) -> dict:
    """Exact marginalized HSS-KSE-R1 (Sherman-Morrison Woodbury, tau0=0 included, K-invariant alpha_0)."""
    n = len(y)
    Xb = np.atleast_2d(np.asarray(X_base, float))
    if Xb.shape[0] != n:
        Xb = Xb.T
    y_mean = float(np.mean(y))
    yc = y - y_mean
    Xc = Xb - Xb.mean(axis=0, keepdims=True)
    m = max(n - 1, 2)

    K_xx = Xc @ Xc.T
    evals, evecs = np.linalg.eigh(0.5 * (K_xx + K_xx.T))
    evals = np.maximum(evals, 0.0)
    Qyc = evecs.T @ yc

    base_levs, base_betas = [], []
    for tau0 in tau0_grid:
        d_inv = 1.0 / (1.0 + tau0 * evals)
        quad0 = max(float(np.sum(d_inv * (Qyc ** 2))), 1e-12)
        logdet0 = float(np.sum(np.log(1.0 + tau0 * evals)))
        base_levs.append(-0.5 * m * math.log(quad0) - 0.5 * logdet0)
        c0_inv_y = evecs @ (d_inv * Qyc)
        w_x = tau0 * (Xc.T @ c0_inv_y)
        b0 = y_mean - float(Xb.mean(axis=0) @ w_x)
        base_betas.append(np.concatenate([[b0], w_x]))

    base_arr = np.array(base_levs)
    lse_base = _logsumexp(base_arr)
    w_tau = np.exp(base_arr - lse_base)
    beta_local = sum(w * b for w, b in zip(w_tau, base_betas))

    K = len(cand_features)
    if K == 0:
        return dict(activated=False, activated_indices=[], post_prob_any=0.0, post_probs=[], log_bfs=[], beta_local=beta_local, cand_fits=[])

    pw = np.full(K, 1.0 / K) if prior_weights is None else np.maximum(np.asarray(prior_weights, float), 1e-12)
    pw = pw / float(np.sum(pw))

    log_bfs, cand_fits = [], []
    for k, Fk in enumerate(cand_features):
        u_raw = np.asarray(Fk, float).ravel()
        u_mean = float(np.mean(u_raw))
        uc = u_raw - u_mean
        u_norm = float(np.linalg.norm(uc))
        if u_norm < 1e-10:
            log_bfs.append(0.0)
            cand_fits.append((np.zeros(1), beta_local))
            continue
        u_hat = uc / (u_norm / math.sqrt(n))
        Qu = evecs.T @ u_hat
        g_levs, g_coefs, g_betas = [], [], []
        for tau0 in tau0_grid:
            d_inv = 1.0 / (1.0 + tau0 * evals)
            quad0 = max(float(np.sum(d_inv * (Qyc ** 2))), 1e-12)
            logdet0 = float(np.sum(np.log(1.0 + tau0 * evals)))
            uC0u = max(float(np.sum(d_inv * (Qu ** 2))), 1e-12)
            uC0y = float(np.sum(d_inv * Qu * Qyc))
            c0_inv_y = evecs @ (d_inv * Qyc)
            c0_inv_u = evecs @ (d_inv * Qu)
            for g in g_grid:
                denom_sm = 1.0 + g * uC0u
                quad_k = max(quad0 - g * (uC0y ** 2) / denom_sm, 1e-12)
                logdet_k = logdet0 + math.log(denom_sm)
                g_levs.append(-0.5 * m * math.log(quad_k) - 0.5 * logdet_k)
                ck_inv_y = c0_inv_y - (g * uC0y / denom_sm) * c0_inv_u
                au_raw = (g * float(u_hat @ ck_inv_y)) / (u_norm / math.sqrt(n))
                w_x = tau0 * (Xc.T @ ck_inv_y)
                b0 = y_mean - float(Xb.mean(axis=0) @ w_x) - au_raw * u_mean
                g_coefs.append(np.array([au_raw]))
                g_betas.append(np.concatenate([[b0], w_x]))
        g_arr = np.array(g_levs)
        lbf_k = float((_logsumexp(g_arr) - math.log(len(g_arr))) - (lse_base - math.log(len(tau0_grid))))
        log_bfs.append(lbf_k)
        wg = np.exp(g_arr - _logsumexp(g_arr))
        cand_fits.append((sum(w * c for w, c in zip(wg, g_coefs)), sum(w * b for w, b in zip(wg, g_betas))))

    log_terms = [math.log(1.0 - alpha_0)] + [math.log(alpha_0 * pw[k]) + log_bfs[k] for k in range(K)]
    lse_all = _logsumexp(np.array(log_terms))
    post_local = math.exp(log_terms[0] - lse_all)
    post_probs = [math.exp(log_terms[k + 1] - lse_all) for k in range(K)]
    post_any = 1.0 - post_local
    activated = post_any > 0.5
    act_idx = [k for k, p in enumerate(post_probs) if p > 0.15] if activated else []
    if activated and not act_idx:
        act_idx = [int(np.argmax(post_probs))]
    return dict(activated=activated, activated_indices=act_idx, post_prob_any=float(post_any), post_probs=post_probs, log_bfs=log_bfs, beta_local=beta_local, cand_fits=cand_fits)


@dataclass
class BoundedAffineEProcess:
    bound_B: float = 5.0
    alpha: float = 0.05
    e_value: float = 1.0
    max_e: float = 1.0
    n_obs: int = 0
    sum_x: float = 0.0
    sum_x2: float = 1e-4
    exp_ids: set[str] = field(default_factory=set)

    def update(self, x_raw: float, margin: float = 0.0, exp_id: str | None = None, fixed_lam: float | None = None) -> bool:
        denom = self.bound_B + abs(margin)
        xc = float(np.clip(x_raw, -self.bound_B, self.bound_B))
        u_t = (xc - margin) / denom
        if fixed_lam is not None:
            lam = float(np.clip(fixed_lam, 0.0, 0.85))
        elif self.n_obs >= 4:
            mu_p = (self.sum_x / self.n_obs - margin) / denom
            v_p = max((self.sum_x2 / self.n_obs) / (denom ** 2), 1e-3)
            lam = float(np.clip(0.5 * max(mu_p, 0.0) / v_p, 0.0, 0.75))
        else:
            lam = 0.0
        self.e_value *= max(1.0 + lam * u_t, 1e-9)
        self.max_e = max(self.max_e, self.e_value)
        self.n_obs += 1
        self.sum_x += xc
        self.sum_x2 += xc * xc
        if exp_id is not None:
            self.exp_ids.add(exp_id)
        return self.e_value >= (1.0 / self.alpha)


@dataclass
class GaussianTensionEProcess:
    """LCN Prop. 8 parameter-level tension e-process testing H0: theta == mu_ref."""
    tau2: float = 0.25
    alpha: float = 0.05
    log_e: float = 0.0
    n_obs: int = 0
    exp_ids: set[str] = field(default_factory=set)

    @property
    def e_value(self) -> float:
        return float(math.exp(min(self.log_e, 50.0)))

    def update(self, est: np.ndarray, cov_est: np.ndarray, mu_ref: np.ndarray, exp_id: str | None = None) -> bool:
        e_v = np.atleast_1d(np.asarray(est, float))
        m_v = np.atleast_1d(np.asarray(mu_ref, float))
        S = np.atleast_2d(np.asarray(cov_est, float))
        d = e_v - m_v
        A = S + self.tau2 * np.eye(len(d))
        _, l1 = np.linalg.slogdet(A)
        _, l0 = np.linalg.slogdet(S + 1e-10 * np.eye(len(d)))
        lbf = float(-0.5 * (l1 - l0) - 0.5 * d @ np.linalg.solve(A, d) + 0.5 * d @ np.linalg.solve(S + 1e-10 * np.eye(len(d)), d))
        self.log_e += lbf
        self.n_obs += 1
        if exp_id is not None:
            self.exp_ids.add(exp_id)
        return self.log_e >= math.log(1.0 / self.alpha)


def merge_e_values_provenance_aware(
    e_records: list[tuple[float, set[str]]],
    weights: list[float] | None = None,
) -> tuple[float, str]:
    """Vovk & Wang (2021) Hybrid E-Merging: arithmetic mean on overlapping exp_ids, product on disjoint."""
    m = len(e_records)
    if m == 0:
        return 1.0, "empty"
    w = [1.0] * m if weights is None else list(weights)
    parent = list(range(m))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(m):
        for j in range(i + 1, m):
            a, b = e_records[i][1], e_records[j][1]
            if (not a) or (not b) or (a & b):
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj

    comps: dict[int, list[int]] = {}
    for i in range(m):
        comps.setdefault(find(i), []).append(i)
    merged = 1.0
    for idxs in comps.values():
        ws = max(sum(w[i] for i in idxs), 1e-12)
        merged *= sum((w[i] / ws) * e_records[i][0] for i in idxs)
    mode = "arithmetic_dependent" if len(comps) == 1 and m > 1 else ("product_independent" if len(comps) == m and m > 1 else "hybrid")
    return float(merged), mode


def forward_prequential_code_nats(y_true: np.ndarray, y_pred: np.ndarray, floor: float = 1e-8) -> float:
    err = np.asarray(y_true, float).ravel() - np.asarray(y_pred, float).ravel()
    mse = max(float(np.mean(err ** 2)), floor)
    return 0.5 * len(err) * math.log(mse)


def counterfactual_forward_credit(y_val: np.ndarray, pred_with: np.ndarray, pred_without: np.ndarray) -> float:
    return float(forward_prequential_code_nats(y_val, pred_without) - forward_prequential_code_nats(y_val, pred_with))


# =====================================================================
# 7. Closed-Form Knowledge-Conditioned Latent Check (LCN Prop. 11)
# =====================================================================
def knowledge_conditioned_passive_latent_cf(
    obs_seq: np.ndarray,
    actions: np.ndarray,
    known_pole: float,
    ridge: float = 1e-5,
) -> np.ndarray:
    """LCN Prop. 11 closed-form check: finds latent direction w matching known dynamics `known_pole`
    even when that source is PASSIVE (not driven by actions!) and buried under slower distractors!
    Minimizes w^T R_cell w / w^T R_free w where R_cell = Cov(o_{t+1} - p o_t | a), R_free = Cov(o_{t+1} - B o_t | a).
    """
    O = np.asarray(obs_seq, float)
    a = np.asarray(actions, int).ravel()
    T, D = len(a), O.shape[1]
    X0, X1 = O[:T], O[1 : T + 1]
    n_act = int(a.max()) + 1
    G = np.zeros((T, n_act))
    G[np.arange(T), a] = 1.0
    Yc = X1 - known_pole * X0
    Yc = Yc - G @ np.linalg.lstsq(G, Yc, rcond=None)[0]
    Z = np.hstack([X0, G])
    Yf = X1 - Z @ np.linalg.lstsq(Z, X1, rcond=None)[0]
    Rc = (Yc.T @ Yc) / max(T, 1)
    Rf = (Yf.T @ Yf) / max(T, 1) + ridge * np.eye(D)
    L = np.linalg.cholesky(0.5 * (Rf + Rf.T))
    Li = np.linalg.inv(L)
    M = Li @ (0.5 * (Rc + Rc.T)) @ Li.T
    ev, U = np.linalg.eigh(0.5 * (M + M.T))
    w = Li.T @ U[:, int(np.argmin(ev))]
    return w / max(float(np.linalg.norm(w)), 1e-12)
