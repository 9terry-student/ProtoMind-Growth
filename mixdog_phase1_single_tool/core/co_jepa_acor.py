"""Canonical Operator JEPA (CO-JEPA) — Phase 1A Non-Gradient ACOR-V3.

Implements:
- Domain-general standardized linear + multi-bandwidth Nystrom RBF features (HUMAN_SPECIFIED_PRIOR).
- Exact fixed PSD matrices S_null (unregularized OLS on well-conditioned PCA span) and S_no_state.
- Symmetrized Anderson-Duffin parallel sum S_cp = S_null : S_no_state.
- Exact Schur-complement reparameterization w = W_+ v + U_0 alpha (||v||=1) enforcing
  w^T S_cp^+ w = 1 (strictly excluding pure nuisance/echo vectors) while permitting exact
  nuisance/echo cancellation along U_0 = ker(S_cp^+).
- Spectral Schur initialization from S_act_full + monotonic Schur-complement ACOR-V3 (A_a >= a_min > 0).
- Stage-2 1D diffeomorphic chart straightening on purified z^(1)(x), accepted strictly by D_select.
- Strictly episode-level 3-way split: D_train / D_select / D_cert (zero selection leakage).
- Observable-only certification gate (APPROVED / ABSTAIN / UNAVAILABLE).
- Gauge-invariant L2(N(0,1)) algebraic law discovery, 2-pair relational transfer, and goal planning.

ZERO gradient steps. ZERO imports from eval/.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from .types import AffineOperator, AlgebraicRelations, CoreDiagnostics, EpisodeBatch


def _sym_eigh_psd(mat: np.ndarray, rel_tol: float = 1e-7) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetrizes a matrix and returns strictly positive eigenpairs above rel_tol * max_eig."""
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    max_eig = float(np.max(eigvals)) if eigvals.size > 0 else 0.0
    if not np.isfinite(max_eig) or max_eig <= 1e-12:
        return np.empty(0, dtype=np.float64), np.empty((mat.shape[0], 0), dtype=np.float64)
    keep = eigvals > (rel_tol * max_eig)
    order = np.argsort(eigvals[keep])[::-1]
    return eigvals[keep][order], eigvecs[:, keep][:, order]


def _split_psd_subspaces(
    mat: np.ndarray, rel_tol: float = 1e-3
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Splits symmetric PSD matrix into (pos_vals, U_plus, U_zero) using rel_tol * max_eig."""
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    max_eig = float(np.max(eigvals)) if eigvals.size > 0 else 0.0
    if not np.isfinite(max_eig) or max_eig <= 1e-12:
        return (
            np.empty(0, dtype=np.float64),
            np.empty((mat.shape[0], 0), dtype=np.float64),
            eigvecs,
        )
    keep = eigvals > (rel_tol * max_eig)
    order = np.argsort(eigvals[keep])[::-1]
    pos_vals = eigvals[keep][order]
    u_plus = eigvecs[:, keep][:, order]
    u_zero = eigvecs[:, ~keep]
    return pos_vals, u_plus, u_zero


def parallel_sum_psd(p_mat: np.ndarray, q_mat: np.ndarray, rel_tol: float = 1e-6) -> np.ndarray:
    """Computes symmetrized Anderson-Duffin parallel sum P : Q = P (P + Q)^+ Q.

    Uses S = P + Q = U Lambda U^T, P_tilde = S^{-1/2} P S^{-1/2}, Q_tilde = I - P_tilde,
    so P : Q = S^{1/2} (P_tilde Q_tilde) (S^{1/2})^T, guaranteed symmetric PSD.
    """
    p_sym = 0.5 * (p_mat + p_mat.T)
    q_sym = 0.5 * (q_mat + q_mat.T)
    vals, vecs = _sym_eigh_psd(p_sym + q_sym, rel_tol=rel_tol)
    if vals.size == 0:
        return np.zeros_like(p_sym)
    sqrt_v = np.sqrt(vals)
    inv_sqrt = vecs / sqrt_v[None, :]
    fwd_sqrt = vecs * sqrt_v[None, :]
    p_tilde = inv_sqrt.T @ p_sym @ inv_sqrt
    q_tilde = inv_sqrt.T @ q_sym @ inv_sqrt
    pq = p_tilde @ q_tilde
    out = fwd_sqrt @ (0.5 * (pq + pq.T)) @ fwd_sqrt.T
    return 0.5 * (out + out.T)


def _schur_solve(
    q_mat: np.ndarray,
    w_plus: np.ndarray,
    u_zero: np.ndarray,
    reg: float,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Solves exact Schur-complement eigenproblem for min_{||v||=1, alpha} (W_+ v + U_0 alpha)^T (Q + reg I) (W_+ v + U_0 alpha).

    Returns (eigvals, eigvecs_v, k_mat) where alpha*(v) = -k_mat @ v (None if U_0 is empty).
    """
    p = q_mat.shape[0]
    h_mat = 0.5 * (q_mat + q_mat.T) + reg * np.eye(p, dtype=np.float64)
    q_pp = w_plus.T @ h_mat @ w_plus
    q_pp = 0.5 * (q_pp + q_pp.T)
    if u_zero.shape[1] == 0:
        eigvals, eigvecs = np.linalg.eigh(q_pp)
        return eigvals, eigvecs, None
    q_0p = u_zero.T @ h_mat @ w_plus
    q_00 = u_zero.T @ h_mat @ u_zero
    q_00 = 0.5 * (q_00 + q_00.T)
    k_mat = np.linalg.solve(q_00, q_0p)
    m_schur = q_pp - q_0p.T @ k_mat
    m_schur = 0.5 * (m_schur + m_schur.T)
    eigvals, eigvecs = np.linalg.eigh(m_schur)
    return eigvals, eigvecs, k_mat


def _reconstruct_w(
    v: np.ndarray,
    w_plus: np.ndarray,
    u_zero: np.ndarray,
    k_mat: Optional[np.ndarray],
) -> np.ndarray:
    if k_mat is None or u_zero.shape[1] == 0:
        return w_plus @ v
    return w_plus @ v - u_zero @ (k_mat @ v)


class GeneralRKHSFeatureMap:
    """Domain-general linear + multi-bandwidth Nystrom RBF feature map (PCA-whitened).

    Fit exclusively on D_train raw sensory observations x.
    """

    def __init__(
        self,
        n_landmarks: int = 48,
        bandwidth_multipliers: Tuple[float, ...] = (0.5, 1.0, 2.0),
        max_pca_dim: int = 40,
        pca_rel_tol: float = 1e-5,
    ) -> None:
        self.n_landmarks = n_landmarks
        self.bandwidth_multipliers = bandwidth_multipliers
        self.max_pca_dim = max_pca_dim
        self.pca_rel_tol = pca_rel_tol

        self.x_mean_: Optional[np.ndarray] = None
        self.x_std_: Optional[np.ndarray] = None
        self.landmarks_: Optional[np.ndarray] = None
        self.bandwidths_: Optional[List[float]] = None
        self.raw_mean_: Optional[np.ndarray] = None
        self.proj_mat_: Optional[np.ndarray] = None
        self.feature_dim_: int = 0

    def _raw_features(self, x: np.ndarray) -> np.ndarray:
        assert self.x_mean_ is not None and self.x_std_ is not None
        assert self.landmarks_ is not None and self.bandwidths_ is not None
        x_std = (x - self.x_mean_) / self.x_std_
        sq_dists = (
            np.sum(x_std ** 2, axis=1, keepdims=True)
            + np.sum(self.landmarks_ ** 2, axis=1)[None, :]
            - 2.0 * (x_std @ self.landmarks_.T)
        )
        sq_dists = np.maximum(sq_dists, 0.0)
        blocks = [x_std]
        for bw in self.bandwidths_:
            blocks.append(np.exp(-sq_dists / (2.0 * bw * bw)))
        return np.concatenate(blocks, axis=1)

    def fit(self, x_train: np.ndarray, rng: np.random.Generator) -> bool:
        """Returns False if observations are degenerate (triggers UNAVAILABLE)."""
        if x_train.ndim != 2 or x_train.shape[0] < 20 or not np.all(np.isfinite(x_train)):
            return False
        mean = np.mean(x_train, axis=0)
        std = np.std(x_train, axis=0)
        if not np.all(np.isfinite(std)) or np.max(std) < 1e-10:
            return False
        std = np.where(std < 1e-8, 1.0, std)
        self.x_mean_ = mean
        self.x_std_ = std

        x_std = (x_train - mean) / std
        uniq_idx = np.unique(np.round(x_std, decimals=8), axis=0, return_index=True)[1]
        if uniq_idx.size < 10:
            return False
        m = min(self.n_landmarks, uniq_idx.size)
        chosen = rng.choice(uniq_idx, size=m, replace=False)
        self.landmarks_ = x_std[chosen].copy()

        sample_n = min(300, x_std.shape[0])
        s_idx = rng.choice(x_std.shape[0], size=sample_n, replace=False)
        xs = x_std[s_idx]
        d2 = (
            np.sum(xs ** 2, axis=1, keepdims=True)
            + np.sum(xs ** 2, axis=1)[None, :]
            - 2.0 * (xs @ xs.T)
        )
        tri = d2[np.triu_indices(sample_n, k=1)]
        pos = tri[tri > 1e-10]
        if pos.size == 0:
            return False
        med_dist = float(np.sqrt(np.median(pos)))
        if not np.isfinite(med_dist) or med_dist < 1e-6:
            return False
        self.bandwidths_ = [med_dist * mult for mult in self.bandwidth_multipliers]

        raw = self._raw_features(x_train)
        self.raw_mean_ = np.mean(raw, axis=0)
        centered = raw - self.raw_mean_
        cov = (centered.T @ centered) / float(centered.shape[0])
        vals, vecs = _sym_eigh_psd(cov, rel_tol=self.pca_rel_tol)
        if vals.size == 0:
            return False
        k = min(self.max_pca_dim, vals.size)
        self.proj_mat_ = vecs[:, :k] / np.sqrt(vals[:k])[None, :]
        self.feature_dim_ = int(k)
        return True

    def transform(self, x: np.ndarray) -> np.ndarray:
        assert self.raw_mean_ is not None and self.proj_mat_ is not None
        raw = self._raw_features(x)
        return (raw - self.raw_mean_) @ self.proj_mat_


class OneDimChartBasis:
    """Domain-general 1D linear + multi-bandwidth quantile RBF basis (PCA-whitened).

    Used in Stage-2 diffeomorphic chart straightening on the Stage-1 purified scalar z^(1)(x).
    Fit exclusively on D_train scalar values.
    """

    def __init__(
        self,
        n_centers: int = 12,
        bandwidths: Tuple[float, ...] = (0.6, 1.2, 2.4),
        max_pca_dim: int = 16,
        pca_rel_tol: float = 1e-6,
    ) -> None:
        self.n_centers = n_centers
        self.bandwidths = bandwidths
        self.max_pca_dim = max_pca_dim
        self.pca_rel_tol = pca_rel_tol

        self.z_mean_: float = 0.0
        self.z_std_: float = 1.0
        self.centers_: Optional[np.ndarray] = None
        self.raw_mean_: Optional[np.ndarray] = None
        self.proj_mat_: Optional[np.ndarray] = None
        self.feature_dim_: int = 0

    def _raw_1d(self, z: np.ndarray) -> np.ndarray:
        assert self.centers_ is not None
        zs = (z - self.z_mean_) / self.z_std_
        blocks = [zs[:, None]]
        for bw in self.bandwidths:
            diff = (zs[:, None] - self.centers_[None, :]) / bw
            blocks.append(np.exp(-0.5 * (diff ** 2)))
        return np.concatenate(blocks, axis=1)

    def fit(self, z_train: np.ndarray) -> bool:
        if z_train.ndim != 1 or z_train.size < 20 or not np.all(np.isfinite(z_train)):
            return False
        zm = float(np.mean(z_train))
        zsd = float(np.std(z_train))
        if not np.isfinite(zsd) or zsd < 1e-10:
            return False
        self.z_mean_ = zm
        self.z_std_ = zsd
        zs = (z_train - zm) / zsd
        self.centers_ = np.quantile(zs, np.linspace(0.02, 0.98, self.n_centers))
        raw = self._raw_1d(z_train)
        self.raw_mean_ = np.mean(raw, axis=0)
        centered = raw - self.raw_mean_
        cov = (centered.T @ centered) / float(centered.shape[0])
        vals, vecs = _sym_eigh_psd(cov, rel_tol=self.pca_rel_tol)
        if vals.size == 0:
            return False
        k = min(self.max_pca_dim, vals.size)
        self.proj_mat_ = vecs[:, :k] / np.sqrt(vals[:k])[None, :]
        self.feature_dim_ = int(k)
        return True

    def transform(self, z: np.ndarray) -> np.ndarray:
        assert self.raw_mean_ is not None and self.proj_mat_ is not None
        raw = self._raw_1d(z)
        return (raw - self.raw_mean_) @ self.proj_mat_


def _extract_transitions(batch: EpisodeBatch) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flattens 1-step transitions (x_t, a_t, x_{t+1})."""
    x0 = batch.obs[:, :-1, :].reshape(-1, batch.obs_dim)
    x1 = batch.obs[:, 1:, :].reshape(-1, batch.obs_dim)
    act = batch.actions.reshape(-1)
    return x0, act, x1


def _extract_kstep(batch: EpisodeBatch, k: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flattens k-step segments (x_t, a_{t:t+k}, x_{t+k})."""
    t_len = batch.horizon
    if k > t_len:
        empty_x = np.empty((0, batch.obs_dim), dtype=np.float64)
        empty_a = np.empty((0, k), dtype=np.int64)
        return empty_x, empty_a, empty_x
    x0_list, a_list, xk_list = [], [], []
    for t in range(t_len - k + 1):
        x0_list.append(batch.obs[:, t, :])
        a_list.append(batch.actions[:, t : t + k])
        xk_list.append(batch.obs[:, t + k, :])
    return (
        np.concatenate(x0_list, axis=0),
        np.concatenate(a_list, axis=0),
        np.concatenate(xk_list, axis=0),
    )


def _scalar_null_error(z0: np.ndarray, z1: np.ndarray) -> float:
    """Exact optimal 1D affine action-blind residual E_null(z)."""
    z0_c = z0 - np.mean(z0)
    z1_c = z1 - np.mean(z1)
    var0 = float(np.mean(z0_c ** 2))
    var1 = float(np.mean(z1_c ** 2))
    if var0 < 1e-12:
        return var1
    cov01 = float(np.mean(z0_c * z1_c))
    slope = cov01 / var0
    resid = z1_c - slope * z0_c
    return float(np.mean(resid ** 2))


def _scalar_no_state_error(z1: np.ndarray, act: np.ndarray, n_actions: int) -> float:
    """Exact state-blind residual E_no_state(z) = E_a[Var(z1 | a)]."""
    total_sq = 0.0
    n_tot = z1.shape[0]
    for a in range(n_actions):
        mask = act == a
        if np.any(mask):
            za = z1[mask]
            total_sq += float(np.sum((za - np.mean(za)) ** 2))
    return total_sq / float(max(n_tot, 1))


def _fit_operators_ols(
    z0: np.ndarray,
    act: np.ndarray,
    z1: np.ndarray,
    n_actions: int,
    a_min: float = 0.05,
    prev_slopes: Optional[np.ndarray] = None,
) -> List[AffineOperator]:
    """Closed-form 1D orientation-preserving OLS (A_a >= a_min > 0).

    If V_a < 1e-12, skips slope update (retains prev_slopes[a] or 1.0) and reprofiles intercept.
    """
    ops: List[AffineOperator] = []
    for a in range(n_actions):
        mask = act == a
        z0_a = z0[mask]
        z1_a = z1[mask]
        m0 = float(np.mean(z0_a))
        m1 = float(np.mean(z1_a))
        v0 = float(np.mean((z0_a - m0) ** 2))
        if v0 < 1e-12:
            slope = float(prev_slopes[a]) if prev_slopes is not None else 1.0
        else:
            cov = float(np.mean((z0_a - m0) * (z1_a - m1)))
            slope = max(a_min, cov / v0)
        intercept = m1 - slope * m0
        ops.append(AffineOperator(a=slope, b=intercept))
    return ops


def _eval_1step_errors(
    z0: np.ndarray,
    act: np.ndarray,
    z1: np.ndarray,
    ops: Sequence[AffineOperator],
    n_actions: int,
) -> Tuple[float, float, float]:
    pred = np.empty_like(z1)
    for a in range(n_actions):
        mask = act == a
        if np.any(mask):
            pred[mask] = ops[a].apply(z0[mask])
    e_act = float(np.mean((z1 - pred) ** 2))
    e_null = _scalar_null_error(z0, z1)
    e_no_state = _scalar_no_state_error(z1, act, n_actions)
    return e_act, e_null, e_no_state


def _eval_kstep_r2(
    z0: np.ndarray,
    act_seq: np.ndarray,
    zk: np.ndarray,
    ops: Sequence[AffineOperator],
    n_actions: int,
) -> float:
    """Observable k-step compositional R^2 against min(k-step null, k-step no-state)."""
    if z0.shape[0] < 10:
        return float("nan")
    z_pred = z0.copy()
    for step in range(act_seq.shape[1]):
        a_step = act_seq[:, step]
        z_next = np.empty_like(z_pred)
        for a in range(n_actions):
            mask = a_step == a
            if np.any(mask):
                z_next[mask] = ops[a].apply(z_pred[mask])
        z_pred = z_next
    e_comp = float(np.mean((zk - z_pred) ** 2))
    e_null_k = _scalar_null_error(z0, zk)
    word_ids = act_seq[:, 0] * n_actions + act_seq[:, 1] if act_seq.shape[1] == 2 else act_seq[:, 0]
    sq_sum = 0.0
    for wid in np.unique(word_ids):
        mask = word_ids == wid
        zw = zk[mask]
        sq_sum += float(np.sum((zw - np.mean(zw)) ** 2))
    e_no_state_k = sq_sum / float(zk.shape[0])
    denom = min(e_null_k, e_no_state_k)
    if denom < 1e-10:
        return float("nan")
    return float(1.0 - e_comp / denom)


class COJEPALearner:
    """Phase 1A Non-Gradient CO-JEPA (Exact Schur-Complement ACOR-V3 + Stage-2 Chart).

    Strictly observable inputs only. Supports mode ablation:
    - mode="co_jepa": full parallel-sum Schur complement (S_null : S_no_state)
    - mode="null_only": Schur complement on S_null only (Ablation 2: vulnerable to action echo)
    - mode="standard_jepa": whitened variance denominator Cov(psi0) (Standard Spectral JEPA baseline)
    """

    def __init__(
        self,
        mode: str = "co_jepa",
        n_landmarks: int = 48,
        max_pca_dim: int = 40,
        cp_rel_tol: float = 1e-3,
        reg_grid: Tuple[float, ...] = (1e-4, 1e-3, 1e-2),
        stage2_reg_grid: Tuple[float, ...] = (1e-5, 1e-4, 1e-3, 1e-2),
        a_min: float = 0.05,
        max_acor_iters: int = 60,
        acor_tol: float = 1e-8,
        n_spec_starts: int = 6,
        enable_stage2: bool = True,
        cert_thresh_act: float = 0.70,
        cert_thresh_state: float = 0.70,
        cert_thresh_comp2: float = 0.65,
        seed: int = 0,
    ) -> None:
        if mode not in ("co_jepa", "null_only", "standard_jepa"):
            raise ValueError(f"Unknown mode: {mode}")
        self.mode = mode
        self.n_landmarks = n_landmarks
        self.max_pca_dim = max_pca_dim
        self.cp_rel_tol = cp_rel_tol
        self.reg_grid = reg_grid
        self.stage2_reg_grid = stage2_reg_grid
        self.a_min = a_min
        self.max_acor_iters = max_acor_iters
        self.acor_tol = acor_tol
        self.n_spec_starts = n_spec_starts
        self.enable_stage2 = enable_stage2
        self.cert_thresh_act = cert_thresh_act
        self.cert_thresh_state = cert_thresh_state
        self.cert_thresh_comp2 = cert_thresh_comp2
        self.seed = seed

        self.feature_map_: Optional[GeneralRKHSFeatureMap] = None
        self.w_: Optional[np.ndarray] = None
        self.chart_basis_: Optional[OneDimChartBasis] = None
        self.w_stage2_: Optional[np.ndarray] = None
        self.use_stage2_: bool = False
        self.z_mean_: float = 0.0
        self.z_std_: float = 1.0
        self.operators_: List[AffineOperator] = []
        self.n_actions_: int = 0
        self.train_ep_indices_: Optional[np.ndarray] = None
        self.diagnostics_: Optional[CoreDiagnostics] = None

    def _build_q_act(
        self,
        psi0_by_a: List[np.ndarray],
        psi1_by_a: List[np.ndarray],
        counts: List[int],
        n_total: int,
        slopes: np.ndarray,
    ) -> np.ndarray:
        """Exact PSD quadratic matrix Q_act(A) after profiling out optimal b_a*(w)."""
        p = psi0_by_a[0].shape[1]
        q_mat = np.zeros((p, p), dtype=np.float64)
        for a in range(len(counts)):
            if counts[a] == 0:
                continue
            diff = psi1_by_a[a] - slopes[a] * psi0_by_a[a]
            q_mat += diff.T @ diff
        q_mat /= float(n_total)
        return 0.5 * (q_mat + q_mat.T)

    def _run_acor_from_start(
        self,
        w_plus: np.ndarray,
        u_zero: np.ndarray,
        psi0: np.ndarray,
        act: np.ndarray,
        psi1: np.ndarray,
        psi0_by_a: List[np.ndarray],
        psi1_by_a: List[np.ndarray],
        counts: List[int],
        n_actions: int,
        reg: float,
        init_w: np.ndarray,
    ) -> Tuple[np.ndarray, List[AffineOperator], float, bool, int]:
        """Monotonic Schur-complement alternating minimization of J1(v, alpha, A)."""
        n_total, p = psi0.shape
        w_cur = init_w.copy()
        prev_slopes = np.ones(n_actions, dtype=np.float64)
        prev_obj = float("inf")
        monotonic_ok = True
        ops: List[AffineOperator] = []
        n_iters = 0

        for it in range(self.max_acor_iters):
            n_iters = it + 1
            z0 = psi0 @ w_cur
            z1 = psi1 @ w_cur
            ops = _fit_operators_ols(
                z0, act, z1, n_actions, a_min=self.a_min, prev_slopes=prev_slopes
            )
            slopes = np.array([op.a for op in ops], dtype=np.float64)
            prev_slopes = slopes

            q_act = self._build_q_act(psi0_by_a, psi1_by_a, counts, n_total, slopes)
            obj_after_ops = float(w_cur @ q_act @ w_cur + reg * (w_cur @ w_cur))
            if obj_after_ops > prev_obj + 1e-8:
                monotonic_ok = False

            eigvals, eigvecs, k_mat = _schur_solve(q_act, w_plus, u_zero, reg)
            v_new = eigvecs[:, 0]
            w_cur = _reconstruct_w(v_new, w_plus, u_zero, k_mat)
            obj_after_v = float(eigvals[0])
            if obj_after_v > obj_after_ops + 1e-8:
                monotonic_ok = False

            if abs(prev_obj - obj_after_v) < self.acor_tol:
                prev_obj = obj_after_v
                break
            prev_obj = obj_after_v

        ops = _fit_operators_ols(
            psi0 @ w_cur, act, psi1 @ w_cur, n_actions, a_min=self.a_min, prev_slopes=prev_slopes
        )
        return w_cur, ops, prev_obj, monotonic_ok, n_iters

    def _fit_acor_stage(
        self,
        psi0_tr: np.ndarray,
        a_tr: np.ndarray,
        psi1_tr: np.ndarray,
        psi0_sel: np.ndarray,
        a_sel: np.ndarray,
        psi1_sel: np.ndarray,
        psi0_sel2: np.ndarray,
        a_sel2: np.ndarray,
        psi2_sel2: np.ndarray,
        reg_grid: Tuple[float, ...],
        stage_tag: str,
    ) -> Tuple[Optional[Tuple[float, np.ndarray, List[AffineOperator], float, str, bool, int]], int]:
        """Runs one complete Schur-complement ACOR-V3 stage with strict D_select validity filtering."""
        n_tr_trans, p = psi0_tr.shape
        psi0_by_a: List[np.ndarray] = []
        psi1_by_a: List[np.ndarray] = []
        counts: List[int] = []
        s_no_state = np.zeros((p, p), dtype=np.float64)
        s_act_full = np.zeros((p, p), dtype=np.float64)

        for a in range(self.n_actions_):
            mask = a_tr == a
            p0a = psi0_tr[mask]
            p1a = psi1_tr[mask]
            p0a_c = p0a - np.mean(p0a, axis=0, keepdims=True)
            p1a_c = p1a - np.mean(p1a, axis=0, keepdims=True)
            psi0_by_a.append(p0a_c)
            psi1_by_a.append(p1a_c)
            counts.append(int(p0a.shape[0]))
            s_no_state += p1a_c.T @ p1a_c
            # Ridge-regularized full-feature action residual for spectral initialization
            gram = (p0a_c.T @ p0a_c) / float(max(p0a_c.shape[0], 1)) + 1e-2 * np.eye(p)
            fa = np.linalg.solve(gram, (p0a_c.T @ p1a_c) / float(max(p0a_c.shape[0], 1)))
            ra = p1a_c - p0a_c @ fa
            s_act_full += ra.T @ ra

        s_no_state = 0.5 * (s_no_state + s_no_state.T) / float(n_tr_trans)
        s_act_full = 0.5 * (s_act_full + s_act_full.T) / float(n_tr_trans)

        # Unregularized OLS action-blind residual S_null with separate centering
        psi0_c = psi0_tr - np.mean(psi0_tr, axis=0, keepdims=True)
        psi1_c = psi1_tr - np.mean(psi1_tr, axis=0, keepdims=True)
        w_null, _, _, _ = np.linalg.lstsq(psi0_c, psi1_c, rcond=1e-7)
        resid_null = psi1_c - psi0_c @ w_null
        s_null = (resid_null.T @ resid_null) / float(n_tr_trans)
        s_null = 0.5 * (s_null + s_null.T)

        if self.mode == "co_jepa":
            s_denom = parallel_sum_psd(s_null, s_no_state, rel_tol=1e-6)
        elif self.mode == "null_only":
            s_denom = s_null
        else:
            s_denom = (psi0_c.T @ psi0_c) / float(n_tr_trans)
            s_denom = 0.5 * (s_denom + s_denom.T)

        vals_cp, u_plus, u_zero = _split_psd_subspaces(s_denom, rel_tol=self.cp_rel_tol)
        if vals_cp.size == 0:
            return None, 0

        w_plus = u_plus / np.sqrt(vals_cp)[None, :]
        r_plus = int(vals_cp.size)

        best_tuple: Optional[Tuple[float, np.ndarray, List[AffineOperator], float, str, bool, int]] = None
        q_unit = self._build_q_act(
            psi0_by_a, psi1_by_a, counts, n_tr_trans, np.ones(self.n_actions_, dtype=np.float64)
        )

        for reg in reg_grid:
            starts: List[Tuple[str, np.ndarray]] = []
            _, ev_spec, k_spec = _schur_solve(s_act_full, w_plus, u_zero, reg)
            n_sp = min(self.n_spec_starts, ev_spec.shape[1])
            for j in range(n_sp):
                starts.append((f"{stage_tag}_spec_{j}", _reconstruct_w(ev_spec[:, j], w_plus, u_zero, k_spec)))
            _, ev_u, k_u = _schur_solve(q_unit, w_plus, u_zero, reg)
            starts.append((f"{stage_tag}_unit_slopes", _reconstruct_w(ev_u[:, 0], w_plus, u_zero, k_u)))

            for start_name, init_w in starts:
                w_cand, ops_cand, _, mono_ok, n_it = self._run_acor_from_start(
                    w_plus=w_plus,
                    u_zero=u_zero,
                    psi0=psi0_tr,
                    act=a_tr,
                    psi1=psi1_tr,
                    psi0_by_a=psi0_by_a,
                    psi1_by_a=psi1_by_a,
                    counts=counts,
                    n_actions=self.n_actions_,
                    reg=reg,
                    init_w=init_w,
                )
                z0_s = psi0_sel @ w_cand
                z1_s = psi1_sel @ w_cand
                if float(np.std(z0_s)) < 1e-9 or not np.all(np.isfinite(z0_s)):
                    continue
                e_act_s, e_null_s, e_nost_s = _eval_1step_errors(
                    z0_s, a_sel, z1_s, ops_cand, self.n_actions_
                )
                if self.mode == "standard_jepa":
                    var_s = float(np.var(z1_s))
                    if var_s < 1e-10:
                        continue
                    score = e_act_s / var_s
                elif self.mode == "null_only":
                    if e_null_s < 1e-10:
                        continue
                    score = e_act_s / e_null_s
                else:
                    if e_null_s < 1e-10 or e_nost_s < 1e-10:
                        continue
                    r2_act_s = 1.0 - e_act_s / e_null_s
                    r2_st_s = 1.0 - e_act_s / e_nost_s
                    r2_c2_s = _eval_kstep_r2(
                        psi0_sel2 @ w_cand, a_sel2, psi2_sel2 @ w_cand, ops_cand, self.n_actions_
                    )
                    if not np.isfinite(r2_c2_s):
                        continue
                    score = -(min(r2_act_s, r2_st_s) + 0.5 * r2_c2_s)

                if np.isfinite(score) and (best_tuple is None or score < best_tuple[0]):
                    best_tuple = (score, w_cand, ops_cand, reg, start_name, mono_ok, n_it)

        return best_tuple, r_plus

    def _encode_raw(self, x: np.ndarray) -> np.ndarray:
        if self.feature_map_ is None or self.w_ is None:
            raise RuntimeError("COJEPALearner is unfitted or UNAVAILABLE.")
        z1 = self.feature_map_.transform(x) @ self.w_
        if self.use_stage2_:
            if self.chart_basis_ is None or self.w_stage2_ is None:
                raise RuntimeError("COJEPALearner stage-2 state is missing.")
            return self.chart_basis_.transform(z1) @ self.w_stage2_
        return z1

    def fit(self, episodes: EpisodeBatch) -> CoreDiagnostics:
        """Fits and certifies strictly using observable episode splits (60/20/20)."""
        rng = np.random.default_rng(self.seed)
        self.n_actions_ = episodes.n_actions
        # Reset all prior fitted state before any early UNAVAILABLE return (P2-3)
        self.feature_map_ = None
        self.w_ = None
        self.chart_basis_ = None
        self.w_stage2_ = None
        self.use_stage2_ = False
        self.z_mean_ = 0.0
        self.z_std_ = 1.0
        self.operators_ = []
        self.train_ep_indices_ = None
        self.diagnostics_ = None

        n_ep = episodes.n_episodes
        if n_ep < 15 or episodes.horizon < 2:
            self.diagnostics_ = CoreDiagnostics(
                status="UNAVAILABLE",
                reason="insufficient_episodes_or_horizon",
            )
            return self.diagnostics_

        # Episode-level disjoint 3-way split (60% train / 20% select / 20% cert)
        perm = rng.permutation(n_ep)
        n_tr = max(6, int(round(0.60 * n_ep)))
        n_sel = max(3, int(round(0.20 * n_ep)))
        if n_tr + n_sel >= n_ep:
            n_tr = n_ep - 6
            n_sel = 3
        self.train_ep_indices_ = perm[:n_tr].copy()
        ep_train = episodes.slice_episodes(perm[:n_tr])
        ep_select = episodes.slice_episodes(perm[n_tr : n_tr + n_sel])
        ep_cert = episodes.slice_episodes(perm[n_tr + n_sel :])

        x0_tr, a_tr, x1_tr = _extract_transitions(ep_train)
        counts = [int(np.sum(a_tr == a)) for a in range(self.n_actions_)]
        if min(counts) < 5:
            self.diagnostics_ = CoreDiagnostics(
                status="UNAVAILABLE",
                reason=f"insufficient_action_coverage:min_count={min(counts)}",
            )
            return self.diagnostics_

        fmap = GeneralRKHSFeatureMap(
            n_landmarks=self.n_landmarks,
            max_pca_dim=self.max_pca_dim,
        )
        all_tr_obs = ep_train.obs.reshape(-1, ep_train.obs_dim)
        if not fmap.fit(all_tr_obs, rng):
            self.diagnostics_ = CoreDiagnostics(
                status="UNAVAILABLE",
                reason="degenerate_sensory_observations",
            )
            return self.diagnostics_
        self.feature_map_ = fmap

        psi0_tr = fmap.transform(x0_tr)
        psi1_tr = fmap.transform(x1_tr)
        p = psi0_tr.shape[1]

        x0_sel, a_sel, x1_sel = _extract_transitions(ep_select)
        psi0_sel = fmap.transform(x0_sel)
        psi1_sel = fmap.transform(x1_sel)
        x0_sel2, a_sel2, x2_sel2 = _extract_kstep(ep_select, 2)
        psi0_sel2 = fmap.transform(x0_sel2)
        psi2_sel2 = fmap.transform(x2_sel2)

        # Stage 1: Ambient sensory purification via exact Schur-complement ACOR-V3
        s1_best, r_plus = self._fit_acor_stage(
            psi0_tr, a_tr, psi1_tr,
            psi0_sel, a_sel, psi1_sel,
            psi0_sel2, a_sel2, psi2_sel2,
            reg_grid=self.reg_grid,
            stage_tag="s1",
        )
        if s1_best is None:
            self.feature_map_ = None
            self.diagnostics_ = CoreDiagnostics(
                status="UNAVAILABLE",
                reason="no_valid_stage1_candidate",
                active_subspace_dim=r_plus,
                feature_dim=p,
            )
            return self.diagnostics_

        best_score, w1_raw, _, best_reg, best_start, mono_ok, n_it = s1_best
        self.w_ = w1_raw
        self.use_stage2_ = False

        # Stage 2: 1D diffeomorphic chart straightening on purified z^(1)(x), strictly D_select gated
        if self.enable_stage2:
            z1_tr_all = fmap.transform(all_tr_obs) @ w1_raw
            cbasis = OneDimChartBasis()
            if cbasis.fit(z1_tr_all):
                s2_best, _ = self._fit_acor_stage(
                    cbasis.transform(psi0_tr @ w1_raw), a_tr, cbasis.transform(psi1_tr @ w1_raw),
                    cbasis.transform(psi0_sel @ w1_raw), a_sel, cbasis.transform(psi1_sel @ w1_raw),
                    cbasis.transform(psi0_sel2 @ w1_raw), a_sel2, cbasis.transform(psi2_sel2 @ w1_raw),
                    reg_grid=self.stage2_reg_grid,
                    stage_tag="s2",
                )
                if s2_best is not None and s2_best[0] < best_score:
                    best_score, w2_raw, _, best_reg, best_start, mono2, n_it2 = s2_best
                    self.chart_basis_ = cbasis
                    self.w_stage2_ = w2_raw
                    self.use_stage2_ = True
                    mono_ok = bool(mono_ok and mono2)
                    n_it = int(n_it + n_it2)

        # Standardize final frozen coordinate on D_train (mean 0, std 1)
        z_tr_all = self._encode_raw(all_tr_obs)
        z_mean = float(np.mean(z_tr_all))
        z_std = float(np.std(z_tr_all))
        if not np.isfinite(z_std) or z_std < 1e-10:
            self.feature_map_ = None
            self.w_ = None
            self.chart_basis_ = None
            self.w_stage2_ = None
            self.use_stage2_ = False
            self.operators_ = []
            self.diagnostics_ = CoreDiagnostics(
                status="UNAVAILABLE",
                reason="zero_variance_selected_coordinate",
                active_subspace_dim=r_plus,
                feature_dim=p,
                selected_reg=best_reg,
                selected_start=best_start,
                monotonic_descent_verified=mono_ok,
                n_acor_iters=n_it,
                select_score=best_score,
            )
            return self.diagnostics_

        self.z_mean_ = z_mean
        self.z_std_ = z_std

        # Refit final operators on standardized D_train coordinates
        z0_tr_std = self.encode(x0_tr)
        z1_tr_std = self.encode(x1_tr)
        self.operators_ = _fit_operators_ols(
            z0_tr_std, a_tr, z1_tr_std, self.n_actions_, a_min=self.a_min
        )

        # Untouched D_cert observable certification gate
        x0_c, a_c, x1_c = _extract_transitions(ep_cert)
        z0_c = self.encode(x0_c)
        z1_c = self.encode(x1_c)
        e_act_c, e_null_c, e_nost_c = _eval_1step_errors(
            z0_c, a_c, z1_c, self.operators_, self.n_actions_
        )
        x0_c2, a_c2, x2_c2 = _extract_kstep(ep_cert, 2)
        if e_null_c < 1e-10 or e_nost_c < 1e-10 or x0_c2.shape[0] < 10:
            self.feature_map_ = None
            self.w_ = None
            self.chart_basis_ = None
            self.w_stage2_ = None
            self.use_stage2_ = False
            self.operators_ = []
            self.diagnostics_ = CoreDiagnostics(
                status="UNAVAILABLE",
                reason="degenerate_cert_denominators_or_k2_support",
                active_subspace_dim=r_plus,
                feature_dim=p,
                selected_reg=best_reg,
                selected_start=best_start,
                monotonic_descent_verified=mono_ok,
                n_acor_iters=n_it,
                select_score=best_score,
                cert_e_act=e_act_c,
                cert_e_null=e_null_c,
                cert_e_no_state=e_nost_c,
            )
            return self.diagnostics_

        r2_act_c = float(1.0 - e_act_c / e_null_c)
        r2_state_c = float(1.0 - e_act_c / e_nost_c)
        r2_comp2_c = _eval_kstep_r2(
            self.encode(x0_c2), a_c2, self.encode(x2_c2), self.operators_, self.n_actions_
        )
        if not np.isfinite(r2_comp2_c):
            self.feature_map_ = None
            self.w_ = None
            self.chart_basis_ = None
            self.w_stage2_ = None
            self.use_stage2_ = False
            self.operators_ = []
            self.diagnostics_ = CoreDiagnostics(
                status="UNAVAILABLE",
                reason="degenerate_cert_k2_denominator",
                active_subspace_dim=r_plus,
                feature_dim=p,
                selected_reg=best_reg,
                selected_start=best_start,
                monotonic_descent_verified=mono_ok,
                n_acor_iters=n_it,
                select_score=best_score,
                cert_r2_act=r2_act_c,
                cert_r2_state=r2_state_c,
                cert_e_act=e_act_c,
                cert_e_null=e_null_c,
                cert_e_no_state=e_nost_c,
            )
            return self.diagnostics_

        passed = (
            np.isfinite(r2_act_c)
            and np.isfinite(r2_state_c)
            and np.isfinite(r2_comp2_c)
            and r2_act_c >= self.cert_thresh_act
            and r2_state_c >= self.cert_thresh_state
            and r2_comp2_c >= self.cert_thresh_comp2
        )
        status = "APPROVED" if passed else "ABSTAIN"
        reason = "passed_observable_cert_gate" if passed else "failed_observable_cert_gate"

        self.diagnostics_ = CoreDiagnostics(
            status=status,
            reason=reason,
            active_subspace_dim=r_plus,
            feature_dim=p,
            selected_reg=best_reg,
            selected_start=best_start,
            monotonic_descent_verified=mono_ok,
            n_acor_iters=n_it,
            select_score=best_score,
            cert_r2_act=r2_act_c,
            cert_r2_state=r2_state_c,
            cert_r2_comp2=r2_comp2_c,
            cert_e_act=e_act_c,
            cert_e_null=e_null_c,
            cert_e_no_state=e_nost_c,
        )
        return self.diagnostics_

    def encode(self, x: np.ndarray) -> np.ndarray:
        return (self._encode_raw(x) - self.z_mean_) / self.z_std_

    def compose_word(self, word: Sequence[int]) -> AffineOperator:
        """Composes action sequence word = (a_0, a_1, ..., a_{k-1}) in execution order."""
        op = AffineOperator(a=1.0, b=0.0)
        for a in word:
            op = self.operators_[int(a)].compose(op)
        return op

    def rollout_latent(self, x0: np.ndarray, action_seqs: np.ndarray) -> np.ndarray:
        """Predicts final latent z_k from x0 and action sequences shape (N, k)."""
        z = self.encode(x0)
        for step in range(action_seqs.shape[1]):
            a_step = action_seqs[:, step]
            z_next = np.empty_like(z)
            for a in range(self.n_actions_):
                mask = a_step == a
                if np.any(mask):
                    z_next[mask] = self.operators_[a].apply(z[mask])
            z = z_next
        return z

    def discover_algebraic_relations(self, tol: float = 0.08) -> AlgebraicRelations:
        """Discovers identity, inverse, commuting, and 2-step equivalences via sign-invariant L2 distance."""
        id_op = AffineOperator(a=1.0, b=0.0)
        m = self.n_actions_

        identities = [a for a in range(m) if self.operators_[a].l2_std_distance(id_op) <= tol]

        inverse_pairs: List[Tuple[int, int]] = []
        for a in range(m):
            for b in range(a, m):
                d_ab = self.compose_word((a, b)).l2_std_distance(id_op)
                d_ba = self.compose_word((b, a)).l2_std_distance(id_op)
                if max(d_ab, d_ba) <= tol:
                    inverse_pairs.append((a, b))

        commuting_pairs: List[Tuple[int, int]] = []
        non_commuting_pairs: List[Tuple[int, int]] = []
        for a in range(m):
            for b in range(a + 1, m):
                d_comm = self.compose_word((a, b)).l2_std_distance(self.compose_word((b, a)))
                if d_comm <= tol:
                    commuting_pairs.append((a, b))
                else:
                    non_commuting_pairs.append((a, b))

        words2 = [(a, b) for a in range(m) for b in range(m)]
        ops2 = [self.compose_word(w) for w in words2]
        word2_equiv: List[Tuple[Tuple[int, int], Tuple[int, int], float]] = []
        for i in range(len(words2)):
            for j in range(i + 1, len(words2)):
                if words2[i] == (words2[j][1], words2[j][0]):
                    continue  # trivial commutation already tracked separately
                d = ops2[i].l2_std_distance(ops2[j])
                if d <= tol:
                    word2_equiv.append((words2[i], words2[j], d))

        return AlgebraicRelations(
            identities=identities,
            inverse_pairs=inverse_pairs,
            commuting_pairs=commuting_pairs,
            non_commuting_pairs=non_commuting_pairs,
            word2_equivalences=word2_equiv,
            tolerance=tol,
        )

    def infer_operator_two_pairs(
        self,
        x0_a: np.ndarray,
        x1_a: np.ndarray,
        x0_b: np.ndarray,
        x1_b: np.ndarray,
        min_sep: float = 0.15,
    ) -> Optional[AffineOperator]:
        """Infers an unseen affine operator from two distinct probe transitions (identifiable!)."""
        z0_a = float(self.encode(x0_a.reshape(1, -1))[0])
        z1_a = float(self.encode(x1_a.reshape(1, -1))[0])
        z0_b = float(self.encode(x0_b.reshape(1, -1))[0])
        z1_b = float(self.encode(x1_b.reshape(1, -1))[0])
        dz0 = z0_b - z0_a
        if abs(dz0) < min_sep:
            return None
        slope = (z1_b - z1_a) / dz0
        intercept = z1_a - slope * z0_a
        return AffineOperator(a=float(slope), b=float(intercept))

    def plan_action_sequence(
        self,
        x_start: np.ndarray,
        x_goal: np.ndarray,
        max_len: int = 4,
        beam_width: int = 64,
    ) -> Tuple[List[int], float]:
        """Beam search in learned 1D operator algebra to reach z_goal from z_start."""
        z_start = float(self.encode(x_start.reshape(1, -1))[0])
        z_goal = float(self.encode(x_goal.reshape(1, -1))[0])

        best_seq: List[int] = []
        best_err = abs(z_start - z_goal)
        frontier: List[Tuple[float, float, List[int]]] = [(best_err, z_start, [])]

        for _ in range(max_len):
            next_frontier: List[Tuple[float, float, List[int]]] = []
            for _, z_cur, seq in frontier:
                for a in range(self.n_actions_):
                    z_nxt = self.operators_[a].a * z_cur + self.operators_[a].b
                    err = abs(z_nxt - z_goal)
                    new_seq = seq + [a]
                    if err < best_err:
                        best_err = err
                        best_seq = new_seq
                    next_frontier.append((err, z_nxt, new_seq))
            next_frontier.sort(key=lambda item: item[0])
            frontier = next_frontier[:beam_width]

        return best_seq, float(best_err)
