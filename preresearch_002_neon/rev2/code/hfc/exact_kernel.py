"""NOUS-HFC Rev 2 Core Module 1: Irreducible Exact Mathematical & Epistemic Kernel (K_exact).

Pure CORE module (zero imports of world, evaluator, run scripts, or torch).
Implements exact non-neural mathematical primitives that MUST NOT be approximated by neural nets:
  1. Pullback Quotient Pseudometrics (Hilbert seminorm + unit-sphere pullback chordal metric + AnchorBall)
  2. Exact Marginalized HSS-KSE-R1 (tau0 marginalized, strict prior mass normalization)
  3. Distribution-Free Anytime-Valid E-Processes (Bounded Affine Betting & Catoni)
  4. Provenance-Aware Vovk-Wang (2021) Hybrid E-Merging:
       - Overlapping experience IDs -> Convex Arithmetic Mean (exact under arbitrary dependence!)
       - Certified disjoint independent experience IDs -> Product Merging
  5. Strict Counterfactual Forward Credit (fixing R013's 'Usage != Truth' contamination flaw!)
"""
from __future__ import annotations
from dataclasses import dataclass, field
import math
import numpy as np


# =====================================================================
# 1. Pullback Quotient Pseudometrics & Anchor Ball
# =====================================================================
def hilbert_seminorm(y1: np.ndarray, y2: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y1, float) - np.asarray(y2, float)) ** 2)))


def unit_chordal_metric(y1: np.ndarray, y2: np.ndarray, eps: float = 1e-10) -> float:
    """Pullback unit-sphere chordal metric ||Phi(y1) - Phi(y2)||_L2. Exact triangle inequality everywhere."""
    a = np.asarray(y1, float).ravel()
    b = np.asarray(y2, float).ravel()
    na = max(float(np.sqrt(np.mean(a ** 2))), eps)
    nb = max(float(np.sqrt(np.mean(b ** 2))), eps)
    return float(np.sqrt(np.mean((a / na - b / nb) ** 2)))


def projective_chordal_metric(y1: np.ndarray, y2: np.ndarray, eps: float = 1e-10) -> float:
    """Sign-invariant projective metric min(||u1-u2||, ||u1+u2||) on RP^{N-1}. Exact metric!"""
    a = np.asarray(y1, float).ravel()
    b = np.asarray(y2, float).ravel()
    na = max(float(np.sqrt(np.mean(a ** 2))), eps)
    nb = max(float(np.sqrt(np.mean(b ** 2))), eps)
    u1, u2 = a / na, b / nb
    return float(min(np.sqrt(np.mean((u1 - u2) ** 2)), np.sqrt(np.mean((u1 + u2) ** 2))))


# =====================================================================
# 2. Exact Marginalized HSS-KSE-R1 (for Evidence-Gated Functional Federation)
# =====================================================================
def _logsumexp(arr: np.ndarray) -> float:
    a = np.asarray(arr, dtype=float)
    m = float(np.max(a))
    return m + math.log(float(np.sum(np.exp(a - m))))


def fit_marginal_hss_subspace(
    X_base: np.ndarray,
    y: np.ndarray,
    cand_features: list[np.ndarray],
    alpha_0: float = 0.05,
    prior_weights: list[float] | None = None,
    tau0_grid: tuple[float, ...] = (0.0, 1e-2, 1e-1, 1.0, 10.0),
    g_grid: tuple[float, ...] = (1.0, 4.0, 16.0, 64.0),
) -> dict:
    """Exact marginalized HSS-KSE-R1 gating K federated/candidate functional features against an
    isotropic ridge baseline H_local on X_base.

    Crucial mathematical distinction (Rev 2):
      - A federated peer prediction u_k = f_peer(X) often lives INSIDE span(X), so we use exact
        Woodbury/Sherman-Morrison marginal likelihood:
          H_local : y - b0 ~ N(0, s2 * (I + tau0 * X X^T))
          H_k     : y - b0 ~ N(0, s2 * (I + tau0 * X X^T + g * u_k u_k^T))
      - Including tau0 = 0.0 identically in BOTH H_local and H_k allows a true 1D federated peer to
        receive its full Bayesian Occam reward (avoiding paying D-dimensional log-determinant cost!)
        while strictly preserving E_{H_local}[BF] == 1!
      - Exact K-invariant prior mass normalization: pi(H_local) = 1 - alpha_0, sum_k pi(H_k) = alpha_0.
    """
    n = len(y)
    Xb = np.asarray(X_base, float)
    if Xb.ndim == 1:
        Xb = Xb[:, None]
    # Exact FWL projection of intercept 1 only (unpenalized scalar mean)
    y_mean = float(np.mean(y))
    yc = y - y_mean
    Xc = Xb - Xb.mean(axis=0, keepdims=True)
    m = max(n - 1, 2)

    # Precompute base covariance C0(tau0) = I + tau0 * Xc Xc^T via eigendecomposition of Xc Xc^T (or Xc^T Xc)
    K_xx = Xc @ Xc.T
    evals, evecs = np.linalg.eigh(0.5 * (K_xx + K_xx.T))
    evals = np.maximum(evals, 0.0)
    Qyc = evecs.T @ yc  # (n,)

    base_log_evs = []
    base_betas = []
    for tau0 in tau0_grid:
        d_inv = 1.0 / (1.0 + tau0 * evals)
        quad0 = max(float(np.sum(d_inv * (Qyc ** 2))), 1e-12)
        logdet0 = float(np.sum(np.log(1.0 + tau0 * evals)))
        # Exact Jeffreys-marginalized log evidence (up to constant depending only on m)
        lev0 = -0.5 * m * math.log(quad0) - 0.5 * logdet0
        base_log_evs.append(lev0)
        # Posterior mean ridge weight on Xc: w = tau0 * Xc^T C0^-1 yc
        c0_inv_y = evecs @ (d_inv * Qyc)
        w_x = tau0 * (Xc.T @ c0_inv_y)
        b0 = y_mean - float(Xb.mean(axis=0) @ w_x)
        base_betas.append(np.concatenate([[b0], w_x]))

    base_log_evs_arr = np.array(base_log_evs)
    lse_base = _logsumexp(base_log_evs_arr)
    w_tau = np.exp(base_log_evs_arr - lse_base)
    beta_local = sum(w * b for w, b in zip(w_tau, base_betas))

    K = len(cand_features)
    if K == 0:
        return dict(
            activated=False,
            activated_indices=[],
            post_prob_any=0.0,
            post_probs=[],
            log_bfs=[],
            beta_local=beta_local,
            cand_fits=[],
        )

    if prior_weights is None:
        pw = np.full(K, 1.0 / K)
    else:
        pw = np.maximum(np.asarray(prior_weights, float), 1e-12)
        pw = pw / float(np.sum(pw))

    log_bfs = []
    cand_fits_per_k = []
    for k, Fk in enumerate(cand_features):
        u_raw = np.asarray(Fk, float).ravel()
        u_mean = float(np.mean(u_raw))
        uc = u_raw - u_mean
        u_norm = float(np.linalg.norm(uc))
        if u_norm < 1e-10:
            log_bfs.append(0.0)
            cand_fits_per_k.append((np.zeros(1), beta_local))
            continue
        # Unit-scaled peer direction (scale invariant!)
        u_hat = uc / (u_norm / math.sqrt(n))
        Qu = evecs.T @ u_hat

        # Exact marginalized log evidence of H_k over (tau0, g) using rank-1 Sherman-Morrison!
        # C_k = C0 + g * u_hat u_hat^T
        # log|C_k| = log|C0| + log(1 + g * u^T C0^-1 u)
        # y^T C_k^-1 y = y^T C0^-1 y - g * (u^T C0^-1 y)^2 / (1 + g * u^T C0^-1 u)
        grid_levs = []
        grid_coefs = []
        grid_betas = []
        for idx_t, tau0 in enumerate(tau0_grid):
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
                lev_k = -0.5 * m * math.log(quad_k) - 0.5 * logdet_k
                grid_levs.append(lev_k)
                # Posterior mean weights: alpha_u (on u_hat) & w_x (on Xc)
                c_k_inv_y = c0_inv_y - (g * uC0y / denom_sm) * c0_inv_u
                alpha_u_hat = g * float(u_hat @ c_k_inv_y)
                alpha_u_raw = alpha_u_hat / (u_norm / math.sqrt(n))
                w_x = tau0 * (Xc.T @ c_k_inv_y)
                b0 = y_mean - float(Xb.mean(axis=0) @ w_x) - alpha_u_raw * u_mean
                grid_coefs.append(np.array([alpha_u_raw]))
                grid_betas.append(np.concatenate([[b0], w_x]))

        grid_levs_arr = np.array(grid_levs)
        # Exact marginalized log BF = log( mean_{tau0, g} p(y|H_k) ) - log( mean_{tau0} p(y|H_local) )
        lse_k = _logsumexp(grid_levs_arr) - math.log(len(grid_levs_arr))
        lse_0 = lse_base - math.log(len(tau0_grid))
        lbf_k = float(lse_k - lse_0)
        log_bfs.append(lbf_k)

        wg = np.exp(grid_levs_arr - _logsumexp(grid_levs_arr))
        coef_k = sum(w * c for w, c in zip(wg, grid_coefs))
        beta_k = sum(w * b for w, b in zip(wg, grid_betas))
        cand_fits_per_k.append((coef_k, beta_k))

    # Strict prior mass normalization: pi(H_local) = 1 - alpha_0, pi(H_k) = alpha_0 * pw[k]
    log_terms = [math.log(1.0 - alpha_0)] + [
        math.log(alpha_0 * pw[k]) + log_bfs[k] for k in range(K)
    ]
    lse_all = _logsumexp(np.array(log_terms))
    post_local = math.exp(log_terms[0] - lse_all)
    post_probs = [math.exp(log_terms[k + 1] - lse_all) for k in range(K)]
    post_any = 1.0 - post_local

    activated = post_any > 0.5
    activated_indices = [k for k, p in enumerate(post_probs) if p > 0.15] if activated else []
    if activated and not activated_indices:
        activated_indices = [int(np.argmax(post_probs))]

    return dict(
        activated=activated,
        activated_indices=activated_indices,
        post_prob_any=float(post_any),
        post_probs=post_probs,
        log_bfs=[float(x) for x in log_bfs],
        beta_local=beta_local,
        cand_fits=cand_fits_per_k,
    )


# =====================================================================
# 3. Distribution-Free Anytime-Valid E-Processes + Vovk-Wang E-Merging
# =====================================================================
@dataclass
class BoundedAffineEProcess:
    """Waudby-Smith & Ramdas (2024) exact affine betting e-process for arbitrary asymmetric X_t in [-B, B]."""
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
        x_clamped = float(np.clip(x_raw, -self.bound_B, self.bound_B))
        u_t = (x_clamped - margin) / denom
        if fixed_lam is not None:
            lam = float(np.clip(fixed_lam, 0.0, 0.85))
        elif self.n_obs >= 4:
            mu_prev = (self.sum_x / self.n_obs - margin) / denom
            v_prev = max((self.sum_x2 / self.n_obs) / (denom ** 2), 1e-3)
            lam = float(np.clip(0.5 * max(mu_prev, 0.0) / v_prev, 0.0, 0.75))
        else:
            lam = 0.0
        self.e_value *= max(1.0 + lam * u_t, 1e-9)
        if self.e_value > self.max_e:
            self.max_e = self.e_value
        self.n_obs += 1
        self.sum_x += x_clamped
        self.sum_x2 += x_clamped * x_clamped
        if exp_id is not None:
            self.exp_ids.add(exp_id)
        return self.e_value >= (1.0 / self.alpha)


@dataclass
class CatoniEProcess:
    """Wang & Ramdas (2023) Catoni e-process for unbounded asymmetric X_t with E[X^2 | F_{t-1}] <= v_bound."""
    v_bound: float = 4.0
    alpha: float = 0.05
    e_value: float = 1.0
    max_e: float = 1.0
    n_obs: int = 0
    sum_x: float = 0.0
    exp_ids: set[str] = field(default_factory=set)

    @staticmethod
    def _psi(u: float) -> float:
        return math.log(1.0 + u + 0.5 * u * u) if u >= 0.0 else -math.log(1.0 - u + 0.5 * u * u)

    def update(self, x_raw: float, margin: float = 0.0, exp_id: str | None = None, fixed_lam: float | None = None) -> bool:
        x = x_raw - margin
        if fixed_lam is not None:
            lam = float(np.clip(fixed_lam, 0.0, 0.5))
        elif self.n_obs >= 4:
            mu_prev = (self.sum_x / self.n_obs) - margin
            lam = float(np.clip(0.5 * max(mu_prev, 0.0) / max(self.v_bound, 1e-4), 0.0, 0.5))
        else:
            lam = 0.0
        self.e_value *= math.exp(self._psi(lam * x)) / (1.0 + 0.5 * (lam ** 2) * self.v_bound)
        if self.e_value > self.max_e:
            self.max_e = self.e_value
        self.n_obs += 1
        self.sum_x += x_raw
        if exp_id is not None:
            self.exp_ids.add(exp_id)
        return self.e_value >= (1.0 / self.alpha)


def merge_e_values_provenance_aware(
    e_records: list[tuple[float, set[str]]],
    weights: list[float] | None = None,
) -> tuple[float, str]:
    """Provenance-Aware Vovk & Wang (2021) Hybrid E-Merging.

    Each record is (e_value, exp_ids_set).
    - Groups records into connected components that share ANY experience ID (overlapping / correlated!).
    - Within each dependent component: merges strictly by CONVEX ARITHMETIC MEAN (exact e-value under
      ARBITRARY unknown dependence by Vovk & Wang 2021!).
    - Across strictly DISJOINT independent components (zero shared exp_ids): merges by PRODUCT
      (exact e-value under independence!).
    Prevents correlated double-counting across heterogeneous learners seeing the same experience!
    """
    m = len(e_records)
    if m == 0:
        return 1.0, "empty"
    if weights is None:
        w = [1.0] * m
    else:
        w = list(weights)

    # Build connected components based on overlapping exp_ids (or empty exp_ids treated conservatively as dependent!)
    parent = list(range(m))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    for i in range(m):
        for j in range(i + 1, m):
            ids_i, ids_j = e_records[i][1], e_records[j][1]
            # Conservative rule: if either has no provenance tag OR they intersect -> dependent!
            if (not ids_i) or (not ids_j) or (ids_i & ids_j):
                union(i, j)

    comps: dict[int, list[int]] = {}
    for i in range(m):
        comps.setdefault(find(i), []).append(i)

    merged = 1.0
    for idxs in comps.values():
        w_sum = sum(w[i] for i in idxs)
        comp_e = sum((w[i] / max(w_sum, 1e-12)) * e_records[i][0] for i in idxs)
        merged *= comp_e

    mode = "arithmetic_dependent" if len(comps) == 1 and m > 1 else (
        "product_independent" if len(comps) == m and m > 1 else "hybrid_clustered"
    )
    return float(merged), mode


# =====================================================================
# 4. Strict Counterfactual Forward Code Credit (Anti-R013-Poisoning)
# =====================================================================
def forward_prequential_code_nats(y_true: np.ndarray, y_pred: np.ndarray, floor: float = 1e-8) -> float:
    """Strict forward Gaussian prequential description length (T/2) * log(MSE) in nats."""
    err = np.asarray(y_true, float).ravel() - np.asarray(y_pred, float).ravel()
    mse = max(float(np.mean(err ** 2)), floor)
    return 0.5 * len(err) * math.log(mse)


def counterfactual_forward_credit(
    y_val: np.ndarray,
    pred_with: np.ndarray,
    pred_without: np.ndarray,
) -> float:
    """Counterfactual forward code gain (nats): positive ONLY if removing concept strictly HURTS forward prediction!
    Fixes R013's 'Usage != Truth' failure where abduction compensated a poisoned factor.
    """
    l_with = forward_prequential_code_nats(y_val, pred_with)
    l_without = forward_prequential_code_nats(y_val, pred_without)
    return float(l_without - l_with)
