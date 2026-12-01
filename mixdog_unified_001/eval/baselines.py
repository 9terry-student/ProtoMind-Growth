"""EVALUATOR_ONLY strong matched baselines and legacy failure comparators for Studies M1-M3.

Provenance: EXTERNAL_RESEARCH_AGENT / EVALUATOR_ONLY (never imported by core/).
"""
from __future__ import annotations

from typing import List, Tuple
import math
import numpy as np


def fit_fresh_ridge(X: np.ndarray, y: np.ndarray, noise_var: float, slab_var: float = 1.0) -> np.ndarray:
    """Matched direct Bayesian ridge baseline (zero prior knowledge across laws)."""
    X_m = np.atleast_2d(np.asarray(X, dtype=float))
    y_v = np.asarray(y, dtype=float).reshape(-1)
    d = X_m.shape[1]
    lam = max(float(noise_var), 1e-6) / max(float(slab_var), 1e-6)
    return np.linalg.solve(X_m.T @ X_m + lam * np.eye(d), X_m.T @ y_v)


class FlatLevel1PhiMixture:
    """LCN-1-style flat Level-1 reuse learner: stores past law point estimates with NO Level-2 subspace sharing."""

    def __init__(self, dim: int, slab_var: float = 1.0, kernel_var: float = 0.08) -> None:
        self.dim = int(dim)
        self.slab_var = float(slab_var)
        self.kernel_var = float(kernel_var)
        self.stored_laws: List[np.ndarray] = []

    def ingest(self, psi_hat: np.ndarray) -> None:
        self.stored_laws.append(np.asarray(psi_hat, dtype=float).reshape(-1))

    def predict_new_law(self, X_tr: np.ndarray, y_tr: np.ndarray, noise_var: float) -> np.ndarray:
        """Select closest stored law by marginal likelihood (or fresh slab if none), with zero meta-subspace."""
        w_fresh = fit_fresh_ridge(X_tr, y_tr, noise_var, self.slab_var)
        if not self.stored_laws:
            return w_fresh
        X_m = np.atleast_2d(np.asarray(X_tr, dtype=float))
        y_v = np.asarray(y_tr, dtype=float).reshape(-1)
        n = y_v.shape[0]
        # Compare fresh slab vs mixture over previously seen point laws (cannot extrapolate to novel laws!)
        best_ll = -float("inf")
        best_w = w_fresh
        # Fresh slab log-evidence
        S_f = self.slab_var * (X_m @ X_m.T) + noise_var * np.eye(n)
        _, ld_f = np.linalg.slogdet(S_f)
        best_ll = -0.5 * (ld_f + float(y_v @ np.linalg.solve(S_f, y_v)))
        for mu_k in self.stored_laws:
            r = y_v - X_m @ mu_k
            S_k = self.kernel_var * (X_m @ X_m.T) + noise_var * np.eye(n)
            _, ld_k = np.linalg.slogdet(S_k)
            ll_k = -0.5 * (ld_k + float(r @ np.linalg.solve(S_k, r)))
            if ll_k > best_ll:
                best_ll = ll_k
                lam = noise_var / self.kernel_var
                best_w = mu_k + np.linalg.solve(X_m.T @ X_m + lam * np.eye(self.dim), X_m.T @ r)
        return best_w


class UncalibratedEBMetaLearner:
    """Naive Empirical Bayes meta-subspace: Cov(psi_hat) - mean(J_rep^-1) with MP noise edge (vulnerable to miscalibrated J!)."""

    def __init__(self, dim: int, bbp_factor: float = 1.25) -> None:
        self.dim = int(dim)
        self.bbp_factor = float(bbp_factor)
        self.psis: List[np.ndarray] = []
        self.j_invs: List[np.ndarray] = []

    def ingest_and_detect_rank(self, psi_hat: np.ndarray, j_rep_inv: np.ndarray) -> int:
        self.psis.append(np.asarray(psi_hat, dtype=float).reshape(-1))
        self.j_invs.append(np.asarray(j_rep_inv, dtype=float))
        m = len(self.psis)
        if m < max(self.dim + 2, 10):
            return 0
        P = np.vstack(self.psis)
        C_emp = np.cov(P, rowvar=False)
        C_noise = np.mean(self.j_invs, axis=0)
        S_est = 0.5 * ((C_emp - C_noise) + (C_emp - C_noise).T)
        eigs_est = np.linalg.eigvalsh(S_est)[::-1]
        # Proper Marchenko-Pastur sample fluctuation edge scaled by total covariance (C_emp)
        s_tot = float(np.max(np.linalg.eigvalsh(C_noise)) + np.median(np.maximum(eigs_est, 0.0)))
        mp_fluct = s_tot * (2.0 * math.sqrt(self.dim / float(m)) + self.dim / float(m))
        bulk = float(np.median(np.maximum(eigs_est, 0.0)))
        thresh = bulk + self.bbp_factor * mp_fluct
        return int(np.sum(eigs_est > thresh))


def single_pass_cf_evictor(cell_preds: List[np.ndarray], y_val: np.ndarray, nat_thresh: float = 1.0) -> Tuple[List[int], List[int]]:
    """F014-N HFC-style single-pass scale-relative drop-one credit eviction (known to evict healthy cells!)."""
    y_v = np.asarray(y_val, dtype=float).reshape(-1)
    n = y_v.shape[0]
    k = len(cell_preds)
    preds = [np.asarray(p, dtype=float).reshape(-1) for p in cell_preds]
    pred_all = np.sum(preds, axis=0)
    mse_all = float(np.mean((y_v - pred_all) ** 2))
    evicted = []
    surviving = []
    for i in range(k):
        pred_wo = pred_all - preds[i]
        mse_wo = float(np.mean((y_v - pred_wo) ** 2))
        cf = 0.5 * n * math.log(max(mse_wo, 1e-12) / max(mse_all, 1e-12))
        if cf < nat_thresh:
            evicted.append(i)
        else:
            surviving.append(i)
    return evicted, surviving


def greedy_single_compensating_remover(
    a_poison: float,
    b_poison: float,
    a_obs: float,
    b_obs: float,
    sum_obs: float,
    n_j: int = 2000,
    n_k: int = 20,
    n_l: int = 20,
    min_rel_gain: float = 0.10,
) -> Tuple[List[int], float]:
    """Genuine iterative greedy single-parameter remover with joint refit (can return 0, 1, or 2 indices).

    At each iteration, tries unpinning each still-pinned borrowed coordinate one at a time, refits all
    unpinned coordinates by exact weighted least squares against (sum_obs with n_j, a_obs with n_k,
    b_obs with n_l), and evaluates held-out own-anchor loss (a - a_obs)^2 + (b - b_obs)^2.
    Under compensating poison (a+delta, b-delta), unpinning a alone pins b=b_poison so refit absorbs
    ~99% of delta; neither single step beats min_rel_gain, so greedy halts with [] (0 removed).
    """
    pinned = {0: float(a_poison), 1: float(b_poison)}
    removed: List[int] = []

    def _solve_and_loss(pin_map: dict) -> float:
        if 0 in pin_map and 1 in pin_map:
            a_hat, b_hat = pin_map[0], pin_map[1]
        elif 1 in pin_map:
            b_hat = pin_map[1]
            a_hat = (n_j * (sum_obs - b_hat) + n_k * a_obs) / float(n_j + n_k)
        elif 0 in pin_map:
            a_hat = pin_map[0]
            b_hat = (n_j * (sum_obs - a_hat) + n_l * b_obs) / float(n_j + n_l)
        else:
            # Both unpinned: exact 2x2 weighted least squares
            H = np.array([[n_j + n_k, n_j], [n_j, n_j + n_l]], dtype=float)
            rhs = np.array([n_j * sum_obs + n_k * a_obs, n_j * sum_obs + n_l * b_obs], dtype=float)
            a_hat, b_hat = np.linalg.solve(H, rhs)
        return float((a_hat - a_obs) ** 2 + (b_hat - b_obs) ** 2)

    last_best_gain = 0.0
    while pinned:
        cur_loss = _solve_and_loss(pinned)
        best_idx = None
        best_loss = cur_loss
        for idx in list(pinned.keys()):
            cand = {k: v for k, v in pinned.items() if k != idx}
            loss_c = _solve_and_loss(cand)
            if loss_c < best_loss:
                best_loss = loss_c
                best_idx = idx
        rel_gain = (cur_loss - best_loss) / max(cur_loss, 1e-12)
        last_best_gain = max(last_best_gain, rel_gain)
        if best_idx is not None and rel_gain >= min_rel_gain:
            del pinned[best_idx]
            removed.append(best_idx)
        else:
            break
    return sorted(removed), float(last_best_gain)


def fixed_z_repeated_gate(stats: List[float], null_bound: float = 0.0, z_thresh: float = 1.96) -> bool:
    """Naive one-sided fixed-z repeated test for H0: E[stat] <= null_bound (violates LIL)."""
    for n in range(2, len(stats) + 1):
        arr = np.asarray(stats[:n], dtype=float) - float(null_bound)
        se = float(np.std(arr, ddof=1) / math.sqrt(n))
        if se > 1e-12 and float(np.mean(arr)) / se > z_thresh:
            return True
    return False


def additive_parent_child_fit(X: np.ndarray, y: np.ndarray, w_parent: np.ndarray, lam: float = 2.0) -> np.ndarray:
    """Additive Level-0 parent anchor ||w - w_parent||^2 (collapses under sign flip w_child = -w_parent)."""
    X_m = np.atleast_2d(np.asarray(X, dtype=float))
    y_v = np.asarray(y, dtype=float).reshape(-1)
    d = X_m.shape[1]
    return np.linalg.solve(X_m.T @ X_m + lam * np.eye(d), X_m.T @ y_v + lam * w_parent)
