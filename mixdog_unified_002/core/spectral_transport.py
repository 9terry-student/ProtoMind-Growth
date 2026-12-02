from __future__ import annotations

import math
from typing import Dict, Optional, Tuple
import numpy as np
from scipy import linalg

from .types import Provenance, SpectralBasis


def _sym(a: np.ndarray) -> np.ndarray:
    return 0.5 * (a + a.T)


def estimate_canonical_innovation_spectrum(
    X: np.ndarray,
    residuals: np.ndarray,
    *,
    reg_frac: float = 1e-10,
) -> SpectralBasis:
    """Estimate the unsupervised, GL(d)-invariant canonical innovation spectrum (Theorem U2-M1).

    Solves M_innov v_j = lambda_j Sigma_x v_j where
      M_innov = C_{xe} Sigma_e^{-1} C_{xe}^T
    is the residual-explained pullback covariance of X. Under any invertible G in GL(d),
    X' = X G^T transforms Sigma_x' = G Sigma_x G^T and M_innov' = G M_innov G^T, so
    eigenvalues lambda_j in [0, 1] are exactly invariant and v_j' = G^{-T} v_j.
    """
    X = np.asarray(X, dtype=np.float64)
    E = np.asarray(residuals, dtype=np.float64)
    if E.ndim == 1:
        E = E[:, None]
    n, d = X.shape
    m = E.shape[1]
    if n <= max(d, m) + 2:
        raise ValueError(f"Need n > max(d, m) + 2 for spectrum estimation, got n={n}, d={d}, m={m}")

    mu_x = X.mean(axis=0)
    mu_e = E.mean(axis=0)
    Xc = X - mu_x
    Ec = E - mu_e

    # Use GL-equivariant solve via QR/SVD of centered matrices (zero coordinate-dependent jitter unless singular)
    cov_x = _sym((Xc.T @ Xc) / float(n - 1))
    cov_e = _sym((Ec.T @ Ec) / float(n - 1))
    cov_xe = (Xc.T @ Ec) / float(n - 1)

    # Guard only against exact rank deficiency while preserving GL(d) equivariance
    evals_e, evecs_e = linalg.eigh(cov_e)
    e_floor = max(float(np.max(evals_e)) * reg_frac, 1e-15)
    inv_cov_e = (evecs_e / np.maximum(evals_e, e_floor)) @ evecs_e.T
    m_innov = _sym(cov_xe @ inv_cov_e @ cov_xe.T)

    # Solve generalized eigenproblem via Cholesky of Sigma_x (exact GL(d) equivariance)
    try:
        L = linalg.cholesky(cov_x, lower=True)
    except linalg.LinAlgError:
        tr_scale = float(np.trace(cov_x)) / max(d, 1)
        L = linalg.cholesky(cov_x + (reg_frac * max(tr_scale, 1e-12)) * np.eye(d), lower=True)

    # Transform to whitened symmetric problem: L^{-1} M_innov L^{-T} u = lambda u
    B = linalg.solve_triangular(L, m_innov, lower=True)
    A_sym = _sym(linalg.solve_triangular(L, B.T, lower=True).T)
    lambdas, U = linalg.eigh(A_sym)
    lambdas = np.clip(lambdas, 0.0, 1.0)
    # Back-transform eigenvectors: v_j = L^{-T} u_j so v_i^T Sigma_x v_j = delta_{ij}
    V = linalg.solve_triangular(L.T, U, lower=False)

    # Sort descending by lambda (highest unexplained innovation first)
    order = np.argsort(lambdas)[::-1]
    lambdas = lambdas[order]
    V = V[:, order]

    # Finite-sample random-correlation null floor (Roy / Marchenko-Pastur upper bulk estimate for m/n)
    r_d = min(0.95, float(d) / float(n))
    r_m = min(0.95, float(m) / float(n))
    mp_floor = float(min(0.9, (math.sqrt(r_d * (1.0 - r_m)) + math.sqrt(r_m * (1.0 - r_d))) ** 2))

    return SpectralBasis(
        eigvecs=V,
        lambdas=lambdas,
        mean_x=mu_x,
        cov_x=cov_x,
        cov_unexp=m_innov,
        noise_floor=mp_floor,
        provenance=Provenance.CORE_GENERATED,
    )


def _normalized_spectral_weights(lambdas: np.ndarray, noise_floor: float, sharpness: float = 2.0) -> np.ndarray:
    """Map raw canonical innovation eigenvalues into smooth [0, 1] innovation weights without hard cutoffs."""
    lam = np.asarray(lambdas, dtype=np.float64)
    lam_max = float(np.max(lam))
    lam_min = float(np.min(lam))
    # Anchor floor near empirical lower bulk / MP floor, staying strictly invariant under GL(d)
    base = min(noise_floor * 0.5, lam_min + 0.15 * max(lam_max - lam_min, 0.0))
    span = max(lam_max - base, 1e-8)
    w = np.clip((lam - base) / span, 0.0, 1.0)
    return np.power(w, sharpness)


class ContinuousSpectralMetricLearner:
    """Coordinate-free Bayesian linear learner induced by an unsupervised SpectralBasis (Theorem U2-M1).

    Zero human block indices: constructs Omega(alpha, beta) = sum_j (alpha*(1-w_j) + beta*w_j)^{-1} v_j v_j^T
    directly from the Core's own canonical innovation spectrum and optimizes (alpha, beta, sigma^2) by exact
    Type-II marginal likelihood on few-shot (X, y) data.
    """

    ALPHA_GRID = (1e-4, 1e-3, 5e-3, 2e-2, 1e-1, 5e-1, 2.0)
    BETA_GRID = (1e-4, 1e-3, 5e-3, 2e-2, 1e-1, 5e-1, 2.0)
    SIGMA2_GRID = (1e-3, 5e-3, 2e-2, 8e-2, 2.5e-1, 8e-1)
    SHARPNESS_GRID = (1.5, 3.0)

    def __init__(self, basis: SpectralBasis) -> None:
        self.basis = basis
        self.w_coef: Optional[np.ndarray] = None
        self.bias: float = 0.0
        self.best_params: Dict[str, float] = {}

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ContinuousSpectralMetricLearner":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        n, d = X.shape
        if d != self.basis.eigvecs.shape[0]:
            raise ValueError(f"Feature dim mismatch: X has {d}, basis has {self.basis.eigvecs.shape[0]}")

        # Project into GL-invariant canonical coordinates U = (X - mu_x) V (each column has unit prior pop variance)
        y_mean = float(np.mean(y))
        yc = y - y_mean
        U = (X - X.mean(axis=0)) @ self.basis.eigvecs  # (n, d), exact GL(d)-invariant matrix!
        x_train_mean = X.mean(axis=0)

        best_lml = -float("inf")
        best_cfg = (0.1, 0.1, 0.1, 2.0)
        best_s = np.ones(d, dtype=np.float64) * 0.1

        for sharp in self.SHARPNESS_GRID:
            w_innov = _normalized_spectral_weights(self.basis.lambdas, self.basis.noise_floor, sharpness=sharp)
            w_known = 1.0 - w_innov
            for alpha in self.ALPHA_GRID:
                for beta in self.BETA_GRID:
                    s = alpha * w_known + beta * w_innov  # (d,) prior variance per canonical mode
                    # Kernel matrix K = U diag(s) U^T is strictly GL(d)-invariant!
                    Us = U * s[None, :]
                    K = Us @ U.T
                    evals_k, evecs_k = linalg.eigh(_sym(K))
                    evals_k = np.maximum(evals_k, 0.0)
                    proj_y = evecs_k.T @ yc
                    proj_y2 = proj_y * proj_y
                    for sig2 in self.SIGMA2_GRID:
                        denom = evals_k + sig2
                        lml = -0.5 * float(np.sum(np.log(denom)) + np.sum(proj_y2 / denom) + n * math.log(2.0 * math.pi))
                        if lml > best_lml:
                            best_lml = lml
                            best_cfg = (alpha, beta, sig2, sharp)
                            best_s = s

        alpha, beta, sig2, sharp = best_cfg
        # Dual solve: w_u = diag(s) U^T (U diag(s) U^T + sig2 I)^{-1} yc
        Us = U * best_s[None, :]
        K_reg = _sym(Us @ U.T) + sig2 * np.eye(n)
        dual_alpha = linalg.solve(K_reg, yc, assume_a="pos")
        w_u = best_s * (U.T @ dual_alpha)
        # Map back to original X coordinates: w_x = V w_u
        self.w_coef = self.basis.eigvecs @ w_u
        self.bias = y_mean - float(x_train_mean @ self.w_coef)

        w_innov_best = _normalized_spectral_weights(self.basis.lambdas, self.basis.noise_floor, sharpness=sharp)
        innov_mass = float(np.sum(best_s * w_innov_best))
        total_mass = float(np.sum(best_s)) + 1e-12
        self.best_params = {
            "alpha_known": float(alpha),
            "beta_innov": float(beta),
            "sigma2": float(sig2),
            "sharpness": float(sharp),
            "log_marginal_likelihood": float(best_lml),
            "innov_prior_share": innov_mass / total_mass,
        }
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.w_coef is None:
            raise RuntimeError("Learner must be fit before predict()")
        X = np.asarray(X, dtype=np.float64)
        return X @ self.w_coef + self.bias


class UniformIsotropicMLLearner:
    """Coordinate-free GL-invariant isotropic ML baseline (alpha == beta, ignores innovation spectrum)."""

    TAU2_GRID = (1e-4, 1e-3, 5e-3, 2e-2, 1e-1, 5e-1, 2.0)
    SIGMA2_GRID = (1e-3, 5e-3, 2e-2, 8e-2, 2.5e-1, 8e-1)

    def __init__(self, cov_x: Optional[np.ndarray] = None) -> None:
        self.cov_x = cov_x
        self.w_coef: Optional[np.ndarray] = None
        self.bias: float = 0.0
        self.best_params: Dict[str, float] = {}

    def fit(self, X: np.ndarray, y: np.ndarray) -> "UniformIsotropicMLLearner":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        n, d = X.shape
        x_mean = X.mean(axis=0)
        y_mean = float(np.mean(y))
        Xc = X - x_mean
        yc = y - y_mean

        if self.cov_x is not None:
            L = linalg.cholesky(_sym(self.cov_x), lower=True)
            U = linalg.solve_triangular(L, Xc.T, lower=True).T
        else:
            # Pure Euclidean isotropic prior: strictly O(d)-invariant under orthogonal rotations Qx (Counterexample U2-C1)
            U = Xc
            L = np.eye(d, dtype=np.float64)

        K0 = _sym(U @ U.T)
        evals_k, evecs_k = linalg.eigh(K0)
        evals_k = np.maximum(evals_k, 0.0)
        proj_y2 = (evecs_k.T @ yc) ** 2

        best_lml = -float("inf")
        best_cfg = (0.1, 0.1)
        for tau2 in self.TAU2_GRID:
            for sig2 in self.SIGMA2_GRID:
                denom = tau2 * evals_k + sig2
                lml = -0.5 * float(np.sum(np.log(denom)) + np.sum(proj_y2 / denom) + n * math.log(2.0 * math.pi))
                if lml > best_lml:
                    best_lml = lml
                    best_cfg = (tau2, sig2)

        tau2, sig2 = best_cfg
        dual_alpha = linalg.solve(tau2 * K0 + sig2 * np.eye(n), yc, assume_a="pos")
        w_u = tau2 * (U.T @ dual_alpha)
        self.w_coef = linalg.solve_triangular(L.T, w_u, lower=False)
        self.bias = y_mean - float(x_mean @ self.w_coef)
        self.best_params = {"tau2": float(tau2), "sigma2": float(sig2), "log_marginal_likelihood": float(best_lml)}
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.w_coef is None:
            raise RuntimeError("Learner must be fit before predict()")
        return np.asarray(X, dtype=np.float64) @ self.w_coef + self.bias
