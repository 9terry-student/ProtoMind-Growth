from __future__ import annotations

"""Persistent-state representation and range-stabilized spectral transport (U3-M1).

Implements:
1. PredictiveStateFilter: Non-gradient (0 optimizer steps) linear predictive state from raw
   (O_t, A_t) trajectories only: the past subspace that predicts future observations.
2. RangeStabilizedSpectralLearner: Projects overcomplete representations onto their
   empirically identifiable effective range (lambda_k >= rel_tol * lambda_1) before
   applying coordinate-free canonical innovation spectrum transport, eliminating G-MIXDOG-03's
   null-space whitening blow-up while preserving exact GL(r_eff) invariance on the identifiable
   range and exact O(d) invariance in ambient space.
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np


@dataclass
class SpectralFitSummary:
    effective_rank: int
    ambient_dim: int
    alpha: float
    beta: float
    noise_var: float
    log_marginal_likelihood: float
    top_eigenvalue_ratio: float


class PredictiveStateFilter:
    """Linear predictive-state filter (oblique projection, 0 gradient steps, observable streams only).

    Past window p_t = [O_t, O_{t-1}, A_{t-1}, ..., O_{t-L+1}, A_{t-L+1}], future f_t = [O_{t+1}, ..., O_{t+H}],
    future actions u_t = [A_t, ..., A_{t+H-1}]. Regress f_t on (p_t, u_t); the state is the rank-r principal
    subspace of the past-attributable prediction p_t B_p. The representation is chosen by what it predicts
    about the future, not by input variance; r minimises episode-fold cross-validated future error.
    """

    def __init__(self, lag: int = 4, horizon: int = 3, ridge: float = 1e-2, n_folds: int = 2) -> None:
        self.lag = max(1, int(lag))
        self.horizon = max(1, int(horizon))
        self.ridge = float(ridge)
        self.n_folds = max(2, int(n_folds))
        self._mean: Optional[np.ndarray] = None
        self._proj: Optional[np.ndarray] = None  # (D_lag, r_s)
        self.cv_error: Optional[np.ndarray] = None

    def build_lag_matrix(self, obs_seq: np.ndarray, act_seq: np.ndarray) -> np.ndarray:
        """Convert (B, T, d_o) and (B, T, d_a) into (B, T, D_lag) strictly causally (past only)."""
        obs_seq = np.asarray(obs_seq, dtype=np.float64)
        act_seq = np.asarray(act_seq, dtype=np.float64)
        if obs_seq.ndim == 2:
            obs_seq = obs_seq[None, :, :]
            act_seq = act_seq[None, :, :]
        B, T, d_o = obs_seq.shape
        d_a = act_seq.shape[2]
        feats = [obs_seq]
        for k in range(1, self.lag):
            o_prev = np.zeros_like(obs_seq)
            a_prev = np.zeros((B, T, d_a), dtype=np.float64)
            if k < T:
                o_prev[:, k:, :] = obs_seq[:, :-k, :]
                a_prev[:, k:, :] = act_seq[:, :-k, :]
            feats.append(o_prev)
            feats.append(a_prev)
        return np.concatenate(feats, axis=-1)

    def _stack(
        self, obs_seq: np.ndarray, act_seq: np.ndarray, burn_in: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        obs_seq = np.asarray(obs_seq, dtype=np.float64)
        act_seq = np.asarray(act_seq, dtype=np.float64)
        past = self.build_lag_matrix(obs_seq, act_seq)
        B, T, _ = obs_seq.shape
        if T - self.horizon <= burn_in:
            raise ValueError(f"sequence length T={T} too short for burn_in={burn_in} and horizon={self.horizon}")
        P, Uf, F, ep = [], [], [], []
        for t in range(burn_in, T - self.horizon):
            P.append(past[:, t, :])
            Uf.append(np.concatenate([act_seq[:, t + k, :] for k in range(self.horizon)], axis=-1))
            F.append(np.concatenate([obs_seq[:, t + 1 + k, :] for k in range(self.horizon)], axis=-1))
            ep.append(np.arange(B))
        return np.concatenate(P), np.concatenate(Uf), np.concatenate(F), np.concatenate(ep)

    def _oblique(self, P: np.ndarray, Uf: np.ndarray, F: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X = np.hstack([P, Uf])
        W = np.linalg.solve(X.T @ X + self.ridge * np.eye(X.shape[1]), X.T @ F)
        return W[: P.shape[1]], W[P.shape[1]:]

    def fit(self, obs_seq: np.ndarray, act_seq: np.ndarray, burn_in: Optional[int] = None) -> "PredictiveStateFilter":
        b_in = (self.lag - 1) if burn_in is None else int(burn_in)
        P, Uf, F, ep = self._stack(obs_seq, act_seq, b_in)
        self._mean = P.mean(axis=0)
        Pc, Uc, Fc = P - self._mean, Uf - Uf.mean(axis=0), F - F.mean(axis=0)
        r_max = min(Pc.shape[1], Fc.shape[1])
        err = np.zeros(r_max, dtype=np.float64)
        fold = ep % self.n_folds
        for k in range(self.n_folds):
            tr, te = fold != k, fold == k
            mp, mu, mf = Pc[tr].mean(axis=0), Uc[tr].mean(axis=0), Fc[tr].mean(axis=0)
            Bp, Bu = self._oblique(Pc[tr] - mp, Uc[tr] - mu, Fc[tr] - mf)
            _, _, vt = np.linalg.svd((Pc[tr] - mp) @ Bp, full_matrices=False)
            resid_te = Fc[te] - mf - (Uc[te] - mu) @ Bu
            ph = (Pc[te] - mp) @ Bp
            for r in range(1, r_max + 1):
                V = vt[:r].T
                err[r - 1] += float(np.sum((resid_te - ph @ V @ V.T) ** 2))
        self.cv_error = err
        r_star = int(np.argmin(err)) + 1
        Bp, _ = self._oblique(Pc, Uc, Fc)
        _, _, vt = np.linalg.svd(Pc @ Bp, full_matrices=False)
        self._proj = Bp @ vt[:r_star].T
        return self

    def transform(self, obs_seq: np.ndarray, act_seq: np.ndarray) -> np.ndarray:
        if self._mean is None or self._proj is None:
            raise RuntimeError("PredictiveStateFilter must be fit before transform")
        squeeze = obs_seq.ndim == 2
        lag_mat = self.build_lag_matrix(obs_seq, act_seq)
        z = (lag_mat - self._mean) @ self._proj
        return z[0] if squeeze else z

    @property
    def state_dim(self) -> int:
        return 0 if self._proj is None else int(self._proj.shape[1])


class RangeStabilizedSpectralLearner:
    """Identifiable-range canonical innovation spectral metric learner (Theorem U3-M1).

    Fixes G-MIXDOG-03's overcomplete whitening blow-up by restricting spectral whitening to the
    empirically identifiable range Im(U_{r_eff}) where lambda_k >= rel_rank_tol * lambda_1.
    - Exact GL(r_eff) invariance on the identifiable signal subspace.
    - Exact O(d) invariance under ambient orthogonal rotations.
    - Zero noise amplification on near-null overcomplete directions.
    """

    def __init__(self, rel_rank_tol: float = 1e-3, ridge_innov: float = 1e-4) -> None:
        self.rel_rank_tol = float(rel_rank_tol)
        self.ridge_innov = float(ridge_innov)
        self._x_mean: Optional[np.ndarray] = None
        self._U_r: Optional[np.ndarray] = None  # (d, r_eff)
        self._V: Optional[np.ndarray] = None  # (r_eff, r_eff) generalized eigenvectors
        self._lam: Optional[np.ndarray] = None  # (r_eff,) innovation spectrum in [0, 1]
        self._w: Optional[np.ndarray] = None  # (r_eff, out_dim)
        self._y_mean: Optional[np.ndarray] = None
        self.summary: Optional[SpectralFitSummary] = None

    def fit_spectrum(self, X_unsup: np.ndarray, E_innov: np.ndarray) -> "RangeStabilizedSpectralLearner":
        """Estimate identifiable range U_r and canonical innovation spectrum (V, lam) from residuals."""
        X = np.asarray(X_unsup, dtype=np.float64)
        E = np.asarray(E_innov, dtype=np.float64)
        if E.ndim == 1:
            E = E[:, None]
        n, d = X.shape
        self._x_mean = X.mean(axis=0)
        Xc = X - self._x_mean
        Ec = E - E.mean(axis=0, keepdims=True)

        cov_x = (Xc.T @ Xc) / max(n - 1, 1)
        cov_x = 0.5 * (cov_x + cov_x.T)
        eigvals, eigvecs = np.linalg.eigh(cov_x)
        idx = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[idx], 0.0)
        eigvecs = eigvecs[:, idx]

        top_ev = max(float(eigvals[0]), 1e-12)
        keep = eigvals >= (self.rel_rank_tol * top_ev)
        r_eff = max(1, int(np.sum(keep)))
        self._U_r = eigvecs[:, :r_eff]

        # Project Xc onto identifiable range (r_eff <= d)
        Zr = Xc @ self._U_r
        cov_z = (Zr.T @ Zr) / max(n - 1, 1)
        cov_z = 0.5 * (cov_z + cov_z.T)
        ev_z, Q_z = np.linalg.eigh(cov_z)
        ev_z = np.maximum(ev_z, 1e-10 * max(float(ev_z.max()), 1.0))
        inv_sqrt = Q_z @ np.diag(1.0 / np.sqrt(ev_z)) @ Q_z.T

        # Canonical innovation matrix M_innov = Cov(E[z | e]) in whitened identifiable coordinates
        W_e = inv_sqrt
        Zw = Zr @ W_e  # Cov(Zw) == I_{r_eff}
        # Fit ridge pullback of Zw from Ec
        G_e = (Ec.T @ Ec) / max(n - 1, 1)
        tr_e = max(float(np.trace(G_e)) / max(G_e.shape[0], 1), 1e-12)
        B_pull = np.linalg.solve(G_e + self.ridge_innov * tr_e * np.eye(G_e.shape[0]), (Ec.T @ Zw) / max(n - 1, 1))
        Zw_hat = Ec @ B_pull
        M_w = (Zw_hat.T @ Zw_hat) / max(n - 1, 1)
        M_w = 0.5 * (M_w + M_w.T)

        lam, Q_m = np.linalg.eigh(M_w)
        order = np.argsort(lam)[::-1]
        lam = np.clip(lam[order], 0.0, 1.0)
        Q_m = Q_m[:, order]

        self._V = W_e @ Q_m  # satisfies V^T cov_z V = I_{r_eff}
        self._lam = lam
        return self

    def _project_spectral_coords(self, X: np.ndarray) -> np.ndarray:
        assert self._x_mean is not None and self._U_r is not None and self._V is not None
        Xc = np.asarray(X, dtype=np.float64) - self._x_mean
        return (Xc @ self._U_r) @ self._V

    def fit_target(self, X_few: np.ndarray, y_few: np.ndarray) -> "RangeStabilizedSpectralLearner":
        """Fit Type-II marginal likelihood over (alpha, beta, noise_var) in spectral coordinates."""
        if self._lam is None:
            raise RuntimeError("fit_spectrum must be called before fit_target")
        U = self._project_spectral_coords(X_few)
        y = np.asarray(y_few, dtype=np.float64)
        squeeze_y = y.ndim == 1
        if squeeze_y:
            y = y[:, None]
        n, r = U.shape
        out_dim = y.shape[1]
        self._y_mean = y.mean(axis=0)
        yc = y - self._y_mean

        grid_ab = np.array([1e-3, 1e-2, 5e-2, 2e-1, 1.0, 4.0], dtype=np.float64)
        grid_sig2 = np.array([1e-3, 1e-2, 5e-2, 2e-1, 1.0, 4.0], dtype=np.float64)
        lam = self._lam

        best_lml = -np.inf
        best_params = (1.0, 1.0, 0.1)
        I_n = np.eye(n)
        for alpha in grid_ab:
            for beta in grid_ab:
                s_vec = np.maximum(alpha * (1.0 - lam) + beta * lam, 1e-6)
                K = (U * s_vec[None, :]) @ U.T
                eig_k, Q_k = np.linalg.eigh(0.5 * (K + K.T))
                eig_k = np.maximum(eig_k, 0.0)
                Qt_y = Q_k.T @ yc
                quad_num = np.sum(Qt_y * Qt_y, axis=1)
                for sig2 in grid_sig2:
                    denom = eig_k + sig2
                    lml = -0.5 * (out_dim * float(np.sum(np.log(denom))) + float(np.sum(quad_num / denom)))
                    if lml > best_lml:
                        best_lml = lml
                        best_params = (float(alpha), float(beta), float(sig2))

        alpha, beta, sig2 = best_params
        s_vec = np.maximum(alpha * (1.0 - lam) + beta * lam, 1e-6)
        prec = np.diag(sig2 / s_vec)
        self._w = np.linalg.solve(U.T @ U + prec, U.T @ yc)
        self.summary = SpectralFitSummary(
            effective_rank=r,
            ambient_dim=int(self._U_r.shape[0]),
            alpha=alpha,
            beta=beta,
            noise_var=sig2,
            log_marginal_likelihood=float(best_lml),
            top_eigenvalue_ratio=float(lam[0]) if len(lam) else 0.0,
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._w is None or self._y_mean is None:
            raise RuntimeError("fit_target must be called before predict")
        U = self._project_spectral_coords(X)
        pred = U @ self._w + self._y_mean
        return pred[:, 0] if pred.shape[1] == 1 else pred


class UniformIsotropicRidgeLearner:
    """Matched uniform isotropic Type-II ML ridge baseline for controlled comparisons."""

    def __init__(self) -> None:
        self._x_mean: Optional[np.ndarray] = None
        self._y_mean: Optional[np.ndarray] = None
        self._w: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "UniformIsotropicRidgeLearner":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if y.ndim == 1:
            y = y[:, None]
        n, d = X.shape
        out_dim = y.shape[1]
        self._x_mean = X.mean(axis=0)
        self._y_mean = y.mean(axis=0)
        Xc = X - self._x_mean
        yc = y - self._y_mean
        K = Xc @ Xc.T
        eig_k, Q_k = np.linalg.eigh(0.5 * (K + K.T))
        eig_k = np.maximum(eig_k, 0.0)
        Qt_y = Q_k.T @ yc
        quad_num = np.sum(Qt_y * Qt_y, axis=1)

        best_lml = -np.inf
        best_ratio = 1.0
        for alpha in (1e-3, 1e-2, 5e-2, 2e-1, 1.0, 4.0):
            for sig2 in (1e-3, 1e-2, 5e-2, 2e-1, 1.0, 4.0):
                denom = alpha * eig_k + sig2
                lml = -0.5 * (out_dim * float(np.sum(np.log(denom))) + float(np.sum(quad_num / denom)))
                if lml > best_lml:
                    best_lml = lml
                    best_ratio = float(sig2 / alpha)
        self._w = np.linalg.solve(Xc.T @ Xc + best_ratio * np.eye(d), Xc.T @ yc)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self._w is not None and self._x_mean is not None and self._y_mean is not None
        Xc = np.asarray(X, dtype=np.float64) - self._x_mean
        pred = Xc @ self._w + self._y_mean
        return pred[:, 0] if pred.shape[1] == 1 else pred
