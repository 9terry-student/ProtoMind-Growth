from __future__ import annotations

"""Strong non-gradient baselines and causal ablations for UFR-002 (NOUS-ESLS).

Avoids weak strawmen: includes CV-tuned full quadratic ridge, CV-tuned RBF kernel ridge,
fixed-menu multi-family selector, matched-complexity random-concept ablation, lossy UFR-001
OPERA bottleneck projector, naive residual threshold detector, and uncalibrated all-pairs selector.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy import linalg

from mixdog_unified_002.core.learner_synthesis import ConceptCellLibrary, synthesize_composed_learner
from mixdog_unified_002.core.spectral_transport import (
    ContinuousSpectralMetricLearner,
    estimate_canonical_innovation_spectrum,
)
from mixdog_unified_002.core.types import CellKind, CellStatus, ConceptCell, Provenance


def _ridge_fit_predict(
    F_tr: np.ndarray,
    Y_tr: np.ndarray,
    F_te: np.ndarray,
    lam: float,
) -> np.ndarray:
    mu_f = F_tr.mean(axis=0)
    mu_y = Y_tr.mean(axis=0)
    Fc = F_tr - mu_f
    Yc = Y_tr - mu_y
    p = Fc.shape[1]
    W = linalg.solve(Fc.T @ Fc + lam * np.eye(p, dtype=np.float64), Fc.T @ Yc, assume_a="pos")
    return (F_te - mu_f) @ W + mu_y


def _quad_features(X: np.ndarray) -> np.ndarray:
    """Full degree-2 polynomial basis: linear + squares + all pairwise products (p = d + d*(d+1)/2)."""
    n, d = X.shape
    cols = [X, X * X]
    for i in range(d):
        for j in range(i + 1, d):
            cols.append((X[:, i] * X[:, j])[:, None])
    return np.hstack(cols)


class RawQuadraticRidge:
    """Strong CV-tuned full degree-2 polynomial ridge baseline on raw observable features."""

    LAM_GRID = (0.1, 1.0, 5.0, 20.0, 80.0, 300.0)

    def __init__(self) -> None:
        self.best_lam: float = 10.0
        self.W: Optional[np.ndarray] = None
        self.mu_f: Optional[np.ndarray] = None
        self.mu_y: Optional[np.ndarray] = None

    def fit(self, X_cal: np.ndarray, Y_cal: np.ndarray, X_val: np.ndarray, Y_val: np.ndarray) -> "RawQuadraticRidge":
        Fc = _quad_features(X_cal)
        Fv = _quad_features(X_val)
        best_mse = float("inf")
        best_lam = self.LAM_GRID[0]
        for lam in self.LAM_GRID:
            pv = _ridge_fit_predict(Fc, Y_cal, Fv, lam=lam)
            mse = float(np.mean(np.sum((Y_val - pv) ** 2, axis=1)))
            if mse < best_mse:
                best_mse = mse
                best_lam = lam
        self.best_lam = best_lam
        # Refit on combined cal+val for a fair strong baseline
        F_all = np.vstack([Fc, Fv])
        Y_all = np.vstack([Y_cal, Y_val])
        self.mu_f = F_all.mean(axis=0)
        self.mu_y = Y_all.mean(axis=0)
        Fac = F_all - self.mu_f
        Yac = Y_all - self.mu_y
        p = Fac.shape[1]
        self.W = linalg.solve(Fac.T @ Fac + best_lam * np.eye(p), Fac.T @ Yac, assume_a="pos")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.W is not None and self.mu_f is not None and self.mu_y is not None
        F = _quad_features(X)
        return (F - self.mu_f) @ self.W + self.mu_y


class RBFKernelRidge:
    """Strong CV-tuned Gaussian RBF kernel ridge regression baseline."""

    GAMMA_MULT = (0.25, 0.5, 1.0, 2.0, 4.0)
    LAM_GRID = (1e-3, 1e-2, 1e-1, 1.0, 5.0)

    def __init__(self) -> None:
        self.X_tr: Optional[np.ndarray] = None
        self.alpha: Optional[np.ndarray] = None
        self.mu_y: Optional[np.ndarray] = None
        self.gamma: float = 0.05

    @staticmethod
    def _sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        a2 = np.sum(A * A, axis=1, keepdims=True)
        b2 = np.sum(B * B, axis=1, keepdims=True).T
        return np.maximum(a2 + b2 - 2.0 * (A @ B.T), 0.0)

    def fit(self, X_cal: np.ndarray, Y_cal: np.ndarray, X_val: np.ndarray, Y_val: np.ndarray) -> "RBFKernelRidge":
        D_cc = self._sq_dists(X_cal, X_cal)
        D_vc = self._sq_dists(X_val, X_cal)
        med = float(np.median(D_cc[D_cc > 0])) if np.any(D_cc > 0) else float(X_cal.shape[1])
        base_g = 1.0 / max(med, 1e-6)
        mu_yc = Y_cal.mean(axis=0)
        Yc = Y_cal - mu_yc

        best_mse = float("inf")
        best_cfg = (base_g, 0.1)
        for gm in self.GAMMA_MULT:
            g = base_g * gm
            K_cc = np.exp(-g * D_cc)
            K_vc = np.exp(-g * D_vc)
            for lam in self.LAM_GRID:
                al = linalg.solve(K_cc + lam * np.eye(len(X_cal)), Yc, assume_a="pos")
                pv = K_vc @ al + mu_yc
                mse = float(np.mean(np.sum((Y_val - pv) ** 2, axis=1)))
                if mse < best_mse:
                    best_mse = mse
                    best_cfg = (g, lam)

        self.gamma, best_lam = best_cfg
        X_all = np.vstack([X_cal, X_val])
        Y_all = np.vstack([Y_cal, Y_val])
        self.X_tr = X_all
        self.mu_y = Y_all.mean(axis=0)
        K_all = np.exp(-self.gamma * self._sq_dists(X_all, X_all))
        self.alpha = linalg.solve(K_all + best_lam * np.eye(len(X_all)), Y_all - self.mu_y, assume_a="pos")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.X_tr is not None and self.alpha is not None and self.mu_y is not None
        K = np.exp(-self.gamma * self._sq_dists(X, self.X_tr))
        return K @ self.alpha + self.mu_y


class FixedMenuSelector:
    """Fixed candidate menu baseline (Level 1: selection from fixed human-provided candidates, zero synthesis)."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.chosen_name: str = "linear"
        self.W: Optional[np.ndarray] = None
        self.mu_f: Optional[np.ndarray] = None
        self.mu_y: Optional[np.ndarray] = None
        self.R_rf: Optional[np.ndarray] = None
        self.b_rf: Optional[np.ndarray] = None

    def _menu_features(self, name: str, X: np.ndarray) -> np.ndarray:
        if name == "linear":
            return X
        if name == "diag_quad":
            return np.hstack([X, X * X])
        if name == "tanh_elem":
            return np.hstack([X, np.tanh(X)])
        if name == "rand_tanh_48":
            assert self.R_rf is not None and self.b_rf is not None
            return np.tanh(X @ self.R_rf + self.b_rf[None, :])
        raise ValueError(name)

    def fit(self, X_cal: np.ndarray, Y_cal: np.ndarray, X_val: np.ndarray, Y_val: np.ndarray) -> "FixedMenuSelector":
        d = X_cal.shape[1]
        self.R_rf = self.rng.standard_normal((d, 48)) / np.sqrt(d)
        self.b_rf = self.rng.uniform(-1.0, 1.0, size=48)
        best_mse = float("inf")
        best_cfg = ("linear", 1.0)
        for name in ("linear", "diag_quad", "tanh_elem", "rand_tanh_48"):
            Fc = self._menu_features(name, X_cal)
            Fv = self._menu_features(name, X_val)
            for lam in (0.1, 1.0, 10.0, 50.0):
                pv = _ridge_fit_predict(Fc, Y_cal, Fv, lam=lam)
                mse = float(np.mean(np.sum((Y_val - pv) ** 2, axis=1)))
                if mse < best_mse:
                    best_mse = mse
                    best_cfg = (name, lam)
        self.chosen_name, best_lam = best_cfg
        F_all = self._menu_features(self.chosen_name, np.vstack([X_cal, X_val]))
        Y_all = np.vstack([Y_cal, Y_val])
        self.mu_f = F_all.mean(axis=0)
        self.mu_y = Y_all.mean(axis=0)
        Fac = F_all - self.mu_f
        p = Fac.shape[1]
        self.W = linalg.solve(Fac.T @ Fac + best_lam * np.eye(p), Fac.T @ (Y_all - self.mu_y), assume_a="pos")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.W is not None and self.mu_f is not None and self.mu_y is not None
        F = self._menu_features(self.chosen_name, X)
        return (F - self.mu_f) @ self.W + self.mu_y


def build_random_concept_library(d_in: int, d_out: int, n_cells: int, seed: int) -> ConceptCellLibrary:
    """Knowledge-content ablation: same ConceptCellLibrary structure, random unit directions instead of learned concepts."""
    rng = np.random.default_rng(seed)
    lib = ConceptCellLibrary()
    for k in range(n_cells):
        p = rng.standard_normal(d_in)
        p /= linalg.norm(p)
        cell = ConceptCell(
            cell_id=lib.next_id("rand_concept"),
            kind=CellKind.LINEAR_CONCEPT,
            parents=(),
            status=CellStatus.ACTIVE,
            era_born=k + 1,
            proj_vec=p,
            proj_bias=0.0,
            out_weights=np.zeros((1, d_out), dtype=np.float64),
            out_bias=np.zeros(d_out, dtype=np.float64),
            provenance=Provenance.HUMAN_SPECIFIED_PRIOR,
        )
        lib.add_cell(cell)
    return lib


def uncalibrated_all_pairs_spawns(
    library: ConceptCellLibrary,
    X_cal: np.ndarray,
    E_cal: np.ndarray,
    X_val: np.ndarray,
    E_val: np.ndarray,
    extra_random_concepts: int = 8,
    seed: int = 0,
) -> bool:
    """Counterexample U2-C3 baseline: screens all concept pairs without Bonferroni/e-process gate."""
    rng = np.random.default_rng(seed)
    d = X_cal.shape[1]
    vecs = [library.eval_concept_scalar(c, X_cal) for c in library.active_cells()]
    vecs_v = [library.eval_concept_scalar(c, X_val) for c in library.active_cells()]
    for _ in range(extra_random_concepts):
        r = rng.standard_normal(d)
        r /= linalg.norm(r)
        vecs.append(X_cal @ r)
        vecs_v.append(X_val @ r)
    base_mse = float(np.mean(np.sum(E_val ** 2, axis=1)))
    best_mse = base_mse
    m = len(vecs)
    for i in range(m):
        for j in range(i + 1, m):
            Fc = (vecs[i] * vecs[j])[:, None]
            Fv = (vecs_v[i] * vecs_v[j])[:, None]
            pv = _ridge_fit_predict(Fc, E_cal, Fv, lam=0.05)
            mse = float(np.mean(np.sum((E_val - pv) ** 2, axis=1)))
            if mse < best_mse:
                best_mse = mse
    # Naive acceptance: any validation MSE improvement without multiple-testing correction
    return best_mse < base_mse * 0.995


def naive_residual_threshold_spawns(E_val: np.ndarray, threshold: float = 0.85) -> bool:
    """Counterexample U2-C2 baseline: spawns a new cell whenever raw residual MSE exceeds threshold."""
    return float(np.mean(np.sum(E_val ** 2, axis=1))) > threshold


def lossy_opera_v1_projection(O_unsup: np.ndarray, residuals: np.ndarray, O_eval: np.ndarray) -> np.ndarray:
    """Reproduces UFR-001 OPERA-v1 lossy 14D bottleneck (10D slab PCA + 4D innovation CCA)."""
    basis = estimate_canonical_innovation_spectrum(O_unsup, residuals)
    # Top 4 innovation directions
    V_innov = basis.eigvecs[:, :4]  # (16, 4)
    # 10D slab PCA on remaining observations (drops 2 dimensions -> rank <= 14 < 16!)
    mu = O_unsup.mean(axis=0)
    Oc = O_unsup - mu
    # Project out 4D innovation coordinates to mirror slab-innov split, then keep top 10 PCA of slab
    U_innov_tr = Oc @ V_innov
    P_slab = Oc - U_innov_tr @ linalg.lstsq(U_innov_tr, Oc)[0]
    _, _, Vt = linalg.svd(P_slab, full_matrices=False)
    V_slab = Vt[:10].T  # (16, 10)
    Oe = O_eval - mu
    return np.hstack([Oe @ V_slab, Oe @ V_innov])


def linear_source_r2(Z_tr: np.ndarray, S_tr: np.ndarray, Z_te: np.ndarray, S_te: np.ndarray) -> float:
    """Multi-output R^2 for linearly decoding ground-truth source block S from representation Z."""
    pred = _ridge_fit_predict(Z_tr, S_tr, Z_te, lam=1e-4)
    ss_res = float(np.sum((S_te - pred) ** 2))
    ss_tot = float(np.sum((S_te - S_te.mean(axis=0, keepdims=True)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def random_knowledge_spectral_learner(
    O_unsup: np.ndarray,
    A_unsup: np.ndarray,
    O_next_era2: np.ndarray,
    seed: int,
) -> ContinuousSpectralMetricLearner:
    """Matched-architecture control where the prior knowledge operator is replaced by a random operator."""
    rng = np.random.default_rng(seed)
    d_o, d_a = O_unsup.shape[1], A_unsup.shape[1]
    W_rand = rng.standard_normal((d_o + d_a, d_o)) * 0.4
    X = np.hstack([O_unsup, A_unsup])
    wrong_resid = O_next_era2 - X @ W_rand
    basis_rand = estimate_canonical_innovation_spectrum(O_unsup, wrong_resid)
    return ContinuousSpectralMetricLearner(basis_rand)
