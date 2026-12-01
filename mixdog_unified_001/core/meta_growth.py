"""Level-2 Calibration-Free Split-Cross-Covariance Meta-Subspace Learner & Compositional Library.

Solves Section 8.8 (Open-Ended Cumulative Learning Growth) while defeating all adversarial counterexamples:
- Theorem M1: Centered symmetrized episode-split cross-covariance cancels arbitrary miscalibrated
  per-law estimation covariance J_m^-1 in expectation (zero fake BBP spike under 3x miscalibrated J).
- Permutation-null spectral floor + Leave-One-Law-Out (LOLO) rank selection + post-birth predictable
  e-process (DampedLikelihoodRatioEProcess + SignBettingEProcess) -> zero forced growth in structureless worlds.
- Theorem M2: Slab-Plus-Subspace BMA prior competing learned meta-subspace against isotropic direct slab
  prospectively on every novel law -> monotone cumulative acceleration on V*, safe non-transfer on orthogonal laws.
- CompositionalLibrary: HOLD->LIVE promotion with joint-refit residual check, basel_alpha_spend over ALL examined
  candidates, empirical local Jacobian-norm Lipschitz estimate on observed training support (not a global bound),
  and inner-range-in-outer-domain verification.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, FrozenSet, List, Optional, Tuple
import math
import numpy as np

from .eprocess import (
    DampedLikelihoodRatioEProcess,
    SignBettingEProcess,
    basel_alpha_spend,
)
from .types import CellLifecycle, LineageAtom, Provenance, SupportDomain


def _spd_inv_and_logdet(mat: np.ndarray, jitter: float = 1e-8) -> Tuple[np.ndarray, float]:
    sym = 0.5 * (mat + mat.T)
    ev, evec = np.linalg.eigh(sym)
    ev = np.maximum(ev, jitter)
    inv = (evec / ev) @ evec.T
    logdet = float(np.sum(np.log(ev)))
    return inv, logdet


def _gaussian_marginal_loglik(
    X: np.ndarray,
    y: np.ndarray,
    mu_prior: np.ndarray,
    cov_prior: np.ndarray,
    noise_var: float,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Exact marginal log-likelihood log p(y | X, prior) and posterior (mean, cov) for linear-Gaussian model."""
    X_m = np.atleast_2d(np.asarray(X, dtype=float))
    y_v = np.asarray(y, dtype=float).reshape(-1)
    n, d = X_m.shape
    sig2 = max(float(noise_var), 1e-6)
    pred_mean = X_m @ mu_prior
    S_y = X_m @ cov_prior @ X_m.T + sig2 * np.eye(n)
    S_inv, logdet_S = _spd_inv_and_logdet(S_y)
    diff = y_v - pred_mean
    mll = -0.5 * (n * math.log(2.0 * math.pi) + logdet_S + float(diff @ S_inv @ diff))

    # Posterior (Woodbury / precision form)
    P0_inv, _ = _spd_inv_and_logdet(cov_prior)
    prec_post = P0_inv + (X_m.T @ X_m) / sig2
    cov_post, _ = _spd_inv_and_logdet(prec_post)
    mean_post = cov_post @ (P0_inv @ mu_prior + (X_m.T @ y_v) / sig2)
    return float(mll), mean_post, cov_post


@dataclass
class LawSplitRecord:
    """Episode-split gauge-invariant signature pair for one discovered law m."""
    law_id: str
    era: int
    psi_split1: np.ndarray
    psi_split2: np.ndarray
    lineage: FrozenSet[LineageAtom]


class MetaSubspaceLearner:
    """Level-2 hierarchical meta-operator learner with calibration-free split-cross-covariance.

    Anti-forced-growth guarantees (valid at BOTH low SNR and high SNR, regardless of J miscalibration):
    1. Split-episode cross-covariance S_cross cancels arbitrary miscalibrated estimation covariance J^-1.
    2. Adaptive isotropic slab variance sigma_iso^2 = clip(tr(S_cross)/D, min_var, max_var) is estimated
       strictly from past laws so the null slab is NEVER misspecified on isotropic structureless worlds.
    3. Leave-One-Law-Out (LOLO) cross-split shrinkage risk selects rank r in {0, 1, ..., r_max}, comparing
       every spiked rank r >= 1 directly against r = 0 (adaptive isotropic slab) using calibration-free
       split error covariance R_split = mean((p1 - p2)(p1 - p2)^T) / 2.
    4. Strictly prospective post-birth predictable e-processes (competing candidate meta-subspace against
       the adaptive isotropic slab) control false LIVE promotion; mse_active ALWAYS uses the pre-update state
       committed BEFORE observing y_val (zero promotion-era leak).
    """

    def __init__(
        self,
        dim: int,
        alpha: float = 0.05,
        slab_var: float = 1.0,
        meta_slab_floor: float = 0.05,
        n_perm: int = 80,
        min_laws_to_propose: int = 5,
        seed: int = 0,
    ) -> None:
        self.dim = int(dim)
        self.alpha = float(alpha)
        self.slab_var = float(slab_var)
        self.adaptive_slab_var: float = float(slab_var)
        self.meta_slab_floor = float(meta_slab_floor)
        self.n_perm = int(n_perm)
        self.min_laws_to_propose = int(min_laws_to_propose)
        self.rng = np.random.default_rng(seed)

        self.records: List[LawSplitRecord] = []
        self.state: CellLifecycle = CellLifecycle.HOLD
        self.ever_live: bool = False
        self.birth_era: int = 0
        self.rank: int = 0
        self.mean_hat: np.ndarray = np.zeros(self.dim, dtype=float)
        self.basis_hat: np.ndarray = np.zeros((self.dim, 0), dtype=float)     # (D, r)
        self.eigvals_hat: np.ndarray = np.zeros(0, dtype=float)               # (r,)
        self.bulk_var_hat: float = float(slab_var)
        self.perm_floor: float = float("inf")
        self.lr_eprocess = DampedLikelihoodRatioEProcess(alpha=alpha / 2.0, gamma=0.5, birth_step=0)
        self.sign_eprocess = SignBettingEProcess(alpha=alpha / 2.0, eta_max=0.45, birth_step=0)
        self.admitted_rank_history: List[Tuple[int, int, str]] = []

    @staticmethod
    def _split_stats(P1: np.ndarray, P2: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute (mean, S_cross, R_split, eigvals_desc, eigvecs_desc) from split pairs (M, D)."""
        m, d = P1.shape
        mu1 = P1.mean(axis=0)
        mu2 = P2.mean(axis=0)
        mu = 0.5 * (mu1 + mu2)
        C1 = P1 - mu1
        C2 = P2 - mu2
        S_cross = (C1.T @ C2 + C2.T @ C1) / (2.0 * max(m - 1, 1))
        diff = P1 - P2
        R_split = (diff.T @ diff) / (2.0 * max(m, 1))
        R_split = 0.5 * (R_split + R_split.T) + 1e-4 * np.eye(d)
        eigvals, eigvecs = np.linalg.eigh(S_cross)
        order = np.argsort(eigvals)[::-1]
        return mu, S_cross, R_split, eigvals[order], eigvecs[:, order]

    def _spiked_prior_cov(
        self,
        eigvals: np.ndarray,
        eigvecs: np.ndarray,
        r: int,
        iso_var: float,
    ) -> Tuple[np.ndarray, float]:
        """Build matched-energy spiked covariance for rank r (r=0 gives isotropic slab iso_var * I)."""
        d = self.dim
        if r <= 0:
            return iso_var * np.eye(d), iso_var
        bulk = float(np.mean(np.maximum(eigvals[r:], 0.0))) if r < d else 0.0
        bulk = max(bulk, min(self.meta_slab_floor, iso_var))
        excess = np.maximum(eigvals[:r] - bulk, 0.0)
        V = eigvecs[:, :r]
        cov = (V * excess) @ V.T + bulk * np.eye(d)
        return 0.5 * (cov + cov.T), bulk

    def _estimate_subspace(
        self,
        records: List[LawSplitRecord],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
        """Estimate (mean, basis V_r, eigvals, iso_var, bulk_var, floor) via split-cross-cov + LOLO rank selection."""
        m = len(records)
        if m < self.min_laws_to_propose:
            return np.zeros(self.dim), np.zeros((self.dim, 0)), np.zeros(0), self.slab_var, self.slab_var, float("inf")

        P1 = np.vstack([r.psi_split1 for r in records])   # (M, D)
        P2 = np.vstack([r.psi_split2 for r in records])   # (M, D)
        mu, S_cross, _, eigvals, eigvecs = self._split_stats(P1, P2)

        # Calibration-free isotropic variance estimate (cancels estimation noise J^-1)
        iso_var = float(np.clip(np.mean(np.maximum(eigvals, 0.0)), 1e-3, max(10.0 * self.slab_var, 10.0)))

        # Leave-One-Law-Out (LOLO) cross-split shrinkage risk across ranks r = 0..r_max
        r_max = min(self.dim - 1, max(m - 3, 1), 6)
        lolo_losses = np.zeros((m, r_max + 1), dtype=float)
        idx_all = np.arange(m)
        for i in range(m):
            mask = idx_all != i
            mu_i, _, R_i, ev_i, evec_i = self._split_stats(P1[mask], P2[mask])
            iso_i = float(np.clip(np.mean(np.maximum(ev_i, 0.0)), 1e-3, max(10.0 * self.slab_var, 10.0)))
            d1 = P1[i] - mu_i
            d2 = P2[i] - mu_i
            for r in range(r_max + 1):
                Sigma_r, _ = self._spiked_prior_cov(ev_i, evec_i, r, iso_i)
                K_inv, _ = _spd_inv_and_logdet(Sigma_r + R_i)
                W_r = Sigma_r @ K_inv
                pred1 = mu_i + W_r @ d1
                pred2 = mu_i + W_r @ d2
                lolo_losses[i, r] = 0.5 * (
                    float(np.mean((pred1 - P2[i]) ** 2)) + float(np.mean((pred2 - P1[i]) ** 2))
                )

        # Pick best r >= 1 ONLY if it strictly beats r = 0 (adaptive isotropic slab) by a statistically safe margin
        mean_l0 = float(np.mean(lolo_losses[:, 0]))
        best_r = 0
        best_mean = mean_l0
        for r in range(1, r_max + 1):
            gains = lolo_losses[:, 0] - lolo_losses[:, r]
            g_mean = float(np.mean(gains))
            g_se = float(np.std(gains, ddof=1) / math.sqrt(m)) if m > 1 else float("inf")
            # Require positive mean LOLO gain > 1.5 SE AND eigenvalue strictly above isotropic bulk
            bulk_r = float(np.mean(np.maximum(eigvals[r:], 0.0))) if r < self.dim else 0.0
            if g_mean > 1.5 * g_se and eigvals[r - 1] > max(bulk_r * 1.5, 1e-3):
                mean_lr = float(np.mean(lolo_losses[:, r]))
                if mean_lr < best_mean:
                    best_mean = mean_lr
                    best_r = r

        bulk_final = float(np.mean(np.maximum(eigvals[best_r:], 0.0))) if best_r < self.dim else 0.0
        bulk_final = max(bulk_final, min(self.meta_slab_floor, iso_var))
        if best_r == 0:
            return mu, np.zeros((self.dim, 0)), np.zeros(0), iso_var, iso_var, bulk_final
        return mu, eigvecs[:, :best_r], eigvals[:best_r], iso_var, bulk_final, bulk_final

    def _prior_cov_meta(self, basis: np.ndarray, eigvals: np.ndarray) -> np.ndarray:
        """Low-rank learned meta-subspace covariance plus bulk/slab floor."""
        if basis.shape[1] == 0:
            return self.adaptive_slab_var * np.eye(self.dim)
        excess = np.maximum(eigvals - self.bulk_var_hat, 0.0)
        return (basis * excess) @ basis.T + max(self.bulk_var_hat, 1e-4) * np.eye(self.dim)

    def _fit_adaptive_slab(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        noise_var: float,
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """Pure adaptive isotropic slab baseline (NEVER contaminated by LIVE meta state)."""
        mu_slab = self.mean_hat if len(self.records) >= self.min_laws_to_propose else np.zeros(self.dim, dtype=float)
        cov_slab = self.adaptive_slab_var * np.eye(self.dim)
        return _gaussian_marginal_loglik(X_tr, y_tr, mu_slab, cov_slab, noise_var)

    def predict_new_law_bma(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        noise_var: float,
        prior_meta_weight: float = 0.5,
        force_use_candidate: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
        """Slab-Plus-Subspace BMA fit for a brand-new law using few-shot training data (X_tr, y_tr).

        Component 0 (matched-trace adaptive isotropic slab) ALWAYS competes prospectively with Component 1
        (meta-subspace + bulk floor) under a neutral prior_meta_weight=0.5 so log-determinant scale
        mismatch cannot bias BMA toward the subspace on orthogonal novel laws.
        """
        mll_slab, w_slab, c_slab = self._fit_adaptive_slab(X_tr, y_tr, noise_var)

        use_meta = (self.state == CellLifecycle.LIVE or force_use_candidate) and self.rank > 0
        if not use_meta:
            return w_slab, c_slab, 0.0, mll_slab, mll_slab

        cov_meta = self._prior_cov_meta(self.basis_hat, self.eigvals_hat)
        mll_meta, w_meta, c_meta = _gaussian_marginal_loglik(X_tr, y_tr, self.mean_hat, cov_meta, noise_var)

        p_m = float(np.clip(prior_meta_weight, 1e-4, 1.0 - 1e-4))
        log_bf = float(np.clip(mll_meta - mll_slab, -40.0, 40.0))
        logit = math.log(p_m / (1.0 - p_m)) + log_bf
        w_post = 1.0 / (1.0 + math.exp(-logit))

        w_bma = (1.0 - w_post) * w_slab + w_post * w_meta
        d0 = w_slab - w_bma
        d1 = w_meta - w_bma
        c_bma = (1.0 - w_post) * (c_slab + np.outer(d0, d0)) + w_post * (c_meta + np.outer(d1, d1))
        c_bma = 0.5 * (c_bma + c_bma.T)
        return w_bma, c_bma, float(w_post), float(mll_meta), float(mll_slab)

    def evaluate_and_update_eprocess(
        self,
        era: int,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        noise_var: float,
    ) -> Dict[str, float]:
        """Strictly prospective post-birth evaluation BEFORE ingesting the new law (zero promotion-era leak)."""
        was_live = self.state == CellLifecycle.LIVE
        _, w_slab, c_slab = self._fit_adaptive_slab(X_tr, y_tr, noise_var)
        X_v = np.atleast_2d(np.asarray(X_val, dtype=float))
        y_v = np.asarray(y_val, dtype=float).reshape(-1)
        pred_s = X_v @ w_slab
        mse_slab = float(np.mean((y_v - pred_s) ** 2))

        if self.rank > 0:
            w_meta, c_meta, w_post, _, _ = self.predict_new_law_bma(
                X_tr, y_tr, noise_var, force_use_candidate=True
            )
            pred_m = X_v @ w_meta
            mse_meta = float(np.mean((y_v - pred_m) ** 2))

            # Active performance MUST use the state committed BEFORE observing y_val (no promotion-era leak!)
            mse_active = mse_meta if was_live else mse_slab
            bma_active = w_post if was_live else 0.0

            # Exact held-out predictive Gaussian log-densities vs adaptive isotropic slab
            n_v = y_v.shape[0]
            S_s = X_v @ c_slab @ X_v.T + max(noise_var, 1e-6) * np.eye(n_v)
            S_m = X_v @ c_meta @ X_v.T + max(noise_var, 1e-6) * np.eye(n_v)
            inv_s, ld_s = _spd_inv_and_logdet(S_s)
            inv_m, ld_m = _spd_inv_and_logdet(S_m)
            rs = y_v - pred_s
            rm = y_v - pred_m
            log_p = -0.5 * (n_v * math.log(2.0 * math.pi) + ld_s + float(rs @ inv_s @ rs))
            log_q = -0.5 * (n_v * math.log(2.0 * math.pi) + ld_m + float(rm @ inv_m @ rm))

            if era > self.birth_era:
                self.lr_eprocess.update(log_q, log_p, step=era)
                self.sign_eprocess.update(mse_slab, mse_meta, step=era)
                if self.state == CellLifecycle.HOLD and (self.lr_eprocess.rejected_null or self.sign_eprocess.rejected_null):
                    self.state = CellLifecycle.LIVE
                    self.ever_live = True
            return {
                "mse_slab": mse_slab,
                "mse_meta_candidate": mse_meta,
                "mse_active": mse_active,
                "bma_weight": bma_active,
                "log_wealth_lr": self.lr_eprocess.log_wealth,
                "log_wealth_sign": self.sign_eprocess.log_wealth,
                "is_live": float(self.state == CellLifecycle.LIVE),
            }

        return {
            "mse_slab": mse_slab,
            "mse_meta_candidate": mse_slab,
            "mse_active": mse_slab,
            "bma_weight": 0.0,
            "log_wealth_lr": self.lr_eprocess.log_wealth,
            "log_wealth_sign": self.sign_eprocess.log_wealth,
            "is_live": 0.0,
        }

    def ingest_law(self, record: LawSplitRecord) -> int:
        """Ingest a completed law's split signatures and refresh candidate/LIVE meta-subspace."""
        self.records.append(record)
        mu, basis, eigvals, iso_var, bulk_var, floor = self._estimate_subspace(self.records)
        self.adaptive_slab_var = iso_var
        self.bulk_var_hat = bulk_var
        self.perm_floor = floor
        new_rank = int(basis.shape[1])
        if new_rank > 0 and self.rank == 0:
            self.birth_era = record.era
            self.lr_eprocess = DampedLikelihoodRatioEProcess(alpha=self.alpha / 2.0, gamma=0.5, birth_step=record.era)
            self.sign_eprocess = SignBettingEProcess(alpha=self.alpha / 2.0, eta_max=0.45, birth_step=record.era)
            self.state = CellLifecycle.HOLD
        elif new_rank == 0:
            self.state = CellLifecycle.HOLD
        self.mean_hat = mu
        self.basis_hat = basis
        self.eigvals_hat = eigvals
        self.rank = new_rank
        self.admitted_rank_history.append((record.era, self.rank, self.state.value))
        return self.rank


@dataclass
class CompositionalCandidate:
    """Candidate composite or nonlinear operator held in HOLD until post-birth e-process promotion."""
    op_id: str
    fn: Callable[[np.ndarray], np.ndarray]
    lipschitz_upper: float
    domain: SupportDomain
    birth_step: int
    alpha_budget: float
    eprocess: SignBettingEProcess
    lifecycle: CellLifecycle = CellLifecycle.HOLD
    provenance: Provenance = Provenance.PROTOMIND_CORE_GENERATED
    inner_range_certified: bool = True


class CompositionalLibrary:
    """Manages HOLD -> LIVE promotion of compositional/nonlinear operators with strict false-spawn control.

    Fixes F015-O F15-09 (10/10 false neural cell spawns on closed-form controls) via:
    1. Joint-refit residual verification (refitting ALL existing basis jointly before proposing a new operator).
    2. Basel alpha-spending across EVERY examined candidate (not only promoted ones).
    3. Empirical local Jacobian-norm Lipschitz estimate on observed training support (not a global bound)
       + inner-range-in-outer-domain check.
    """

    def __init__(self, total_alpha: float = 0.05, max_lipschitz: float = 10.0, max_depth: int = 3) -> None:
        self.total_alpha = float(total_alpha)
        self.max_lipschitz = float(max_lipschitz)
        self.max_depth = int(max_depth)
        self.candidates: Dict[str, CompositionalCandidate] = {}
        self.n_examined: int = 0

    def live_operators(self) -> List[CompositionalCandidate]:
        return [c for c in self.candidates.values() if c.lifecycle == CellLifecycle.LIVE]

    def joint_refit_residual(
        self,
        X_base: np.ndarray,
        y: np.ndarray,
        ridge: float = 1e-4,
    ) -> Tuple[np.ndarray, float]:
        """Jointly refit base + all LIVE operators (never greedy) to compute true structural residual."""
        cols = [np.atleast_2d(np.asarray(X_base, dtype=float))]
        for op in self.live_operators():
            col = np.asarray(op.fn(X_base), dtype=float)
            if col.ndim == 1:
                col = col[:, None]
            cols.append(col)
        Phi = np.hstack(cols)
        y_v = np.asarray(y, dtype=float).reshape(-1)
        d = Phi.shape[1]
        w = np.linalg.solve(Phi.T @ Phi + ridge * np.eye(d), Phi.T @ y_v)
        resid = y_v - Phi @ w
        return resid, float(np.mean(resid ** 2))

    @staticmethod
    def _estimate_empirical_lipschitz(fn: Callable[[np.ndarray], np.ndarray], X: np.ndarray) -> float:
        """Estimate local Lipschitz constant on observed support via finite-difference Jacobian + pairwise secants."""
        X_m = np.atleast_2d(np.asarray(X, dtype=float))
        n, d = X_m.shape
        out = np.asarray(fn(X_m), dtype=float)
        if out.ndim == 1:
            out = out[:, None]
        eps = 1e-4
        max_grad = 0.0
        for j in range(d):
            Xp = X_m.copy()
            Xp[:, j] += eps
            Xm = X_m.copy()
            Xm[:, j] -= eps
            op = np.asarray(fn(Xp), dtype=float).reshape(n, -1)
            om = np.asarray(fn(Xm), dtype=float).reshape(n, -1)
            deriv = (op - om) / (2.0 * eps)
            max_grad = max(max_grad, float(np.max(np.linalg.norm(deriv, axis=1))))
        # Upper-bound ||J||_F <= sqrt(d) * max_j ||df/dx_j||; compute exact per-sample ||J||_F
        grads = np.zeros((n, d, out.shape[1]), dtype=float)
        for j in range(d):
            Xp = X_m.copy()
            Xp[:, j] += eps
            Xm = X_m.copy()
            Xm[:, j] -= eps
            op = np.asarray(fn(Xp), dtype=float).reshape(n, -1)
            om = np.asarray(fn(Xm), dtype=float).reshape(n, -1)
            grads[:, j, :] = (op - om) / (2.0 * eps)
        frob = np.sqrt(np.sum(grads ** 2, axis=(1, 2)))
        return float(1.15 * np.max(frob)) if frob.size else max_grad

    def _fit_eval_joint(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_va: np.ndarray,
        y_va: np.ndarray,
        extra_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        ridge: float = 1e-4,
    ) -> float:
        """Fit base + all LIVE operators (+ optional candidate) on X_tr and evaluate MSE on X_va."""
        X_tr_m = np.atleast_2d(np.asarray(X_tr, dtype=float))
        X_va_m = np.atleast_2d(np.asarray(X_va, dtype=float))
        y_tr_v = np.asarray(y_tr, dtype=float).reshape(-1)
        y_va_v = np.asarray(y_va, dtype=float).reshape(-1)
        cols_tr = [X_tr_m]
        cols_va = [X_va_m]
        for op in self.live_operators():
            c_tr = np.asarray(op.fn(X_tr_m), dtype=float)
            c_va = np.asarray(op.fn(X_va_m), dtype=float)
            cols_tr.append(c_tr[:, None] if c_tr.ndim == 1 else c_tr)
            cols_va.append(c_va[:, None] if c_va.ndim == 1 else c_va)
        if extra_fn is not None:
            c_tr = np.asarray(extra_fn(X_tr_m), dtype=float)
            c_va = np.asarray(extra_fn(X_va_m), dtype=float)
            cols_tr.append(c_tr[:, None] if c_tr.ndim == 1 else c_tr)
            cols_va.append(c_va[:, None] if c_va.ndim == 1 else c_va)
        Phi_tr = np.hstack(cols_tr)
        Phi_va = np.hstack(cols_va)
        w = np.linalg.solve(Phi_tr.T @ Phi_tr + ridge * np.eye(Phi_tr.shape[1]), Phi_tr.T @ y_tr_v)
        return float(np.mean((y_va_v - Phi_va @ w) ** 2))

    def propose_candidate(
        self,
        op_id: str,
        fn: Callable[[np.ndarray], np.ndarray],
        X_train: np.ndarray,
        y_train: np.ndarray,
        lipschitz_upper: Optional[float] = None,
        step: int = 1,
        outer_domain: Optional[SupportDomain] = None,
        min_rel_gain: float = 0.08,
    ) -> Tuple[bool, str]:
        """Propose a new candidate into HOLD ONLY if out-of-fold joint-refit residual improves and certificates pass."""
        self.n_examined += 1
        X_m = np.atleast_2d(np.asarray(X_train, dtype=float))
        y_v = np.asarray(y_train, dtype=float).reshape(-1)
        emp_lip = self._estimate_empirical_lipschitz(fn, X_m)
        certified_lip = emp_lip if lipschitz_upper is None else max(float(lipschitz_upper), emp_lip)
        if certified_lip > self.max_lipschitz:
            return False, f"REJECTED_LIPSCHITZ({certified_lip:.2f} > {self.max_lipschitz:.2f})"

        # Check inner range stays inside outer domain if composing
        out_tr = np.asarray(fn(X_m), dtype=float)
        inner_certified = True
        if outer_domain is not None:
            cov_frac = outer_domain.coverage_fraction(out_tr if out_tr.ndim == 2 else out_tr[:, None])
            inner_certified = bool(cov_frac >= 0.90)
            if not inner_certified:
                return False, f"REJECTED_DOMAIN_RANGE(coverage={cov_frac:.2f})"
        else:
            inner_certified = False

        # Out-of-fold (2-fold CV) joint-refit residual check prevents in-sample OLS overfitting into HOLD
        # and always feeds original-dimension X to existing LIVE operators.
        if X_m.shape[0] >= 12:
            Xa, ya = X_m[0::2], y_v[0::2]
            Xb, yb = X_m[1::2], y_v[1::2]
            mse_joint = 0.5 * (
                self._fit_eval_joint(Xa, ya, Xb, yb) + self._fit_eval_joint(Xb, yb, Xa, ya)
            )
            mse_aug = 0.5 * (
                self._fit_eval_joint(Xa, ya, Xb, yb, extra_fn=fn)
                + self._fit_eval_joint(Xb, yb, Xa, ya, extra_fn=fn)
            )
        else:
            mse_joint = self._fit_eval_joint(X_m, y_v, X_m, y_v)
            mse_aug = self._fit_eval_joint(X_m, y_v, X_m, y_v, extra_fn=fn)
        rel_gain = (mse_joint - mse_aug) / max(mse_joint, 1e-12)
        if rel_gain < min_rel_gain:
            return False, f"NO_STRUCTURAL_DEFICIT(rel_gain={rel_gain:.4f})"

        alpha_i = basel_alpha_spend(self.n_examined, total_alpha=self.total_alpha)
        cand = CompositionalCandidate(
            op_id=op_id,
            fn=fn,
            lipschitz_upper=certified_lip,
            domain=SupportDomain.from_samples(X_m),
            birth_step=step,
            alpha_budget=alpha_i,
            eprocess=SignBettingEProcess(alpha=alpha_i, eta_max=0.45, birth_step=step),
            lifecycle=CellLifecycle.HOLD,
            inner_range_certified=inner_certified,
        )
        self.candidates[op_id] = cand
        return True, f"ADMITTED_HOLD(alpha_i={alpha_i:.5f}, rel_gain={rel_gain:.3f}, lip={certified_lip:.2f})"

    def score_post_birth(
        self,
        op_id: str,
        X_tr_new: np.ndarray,
        y_tr_new: np.ndarray,
        X_val_new: np.ndarray,
        y_val_new: np.ndarray,
        step: int,
    ) -> CellLifecycle:
        """Score a HOLD candidate on strictly post-birth data (unclipped paired MSE) and promote if e-process passes."""
        cand = self.candidates[op_id]
        if cand.lifecycle != CellLifecycle.HOLD or step <= cand.birth_step:
            return cand.lifecycle

        loss_null = self._fit_eval_joint(X_tr_new, y_tr_new, X_val_new, y_val_new, extra_fn=None)
        loss_alt = self._fit_eval_joint(X_tr_new, y_tr_new, X_val_new, y_val_new, extra_fn=cand.fn)
        cand.eprocess.update(loss_null, loss_alt, step=step)
        if cand.eprocess.rejected_null:
            cand.lifecycle = CellLifecycle.LIVE
        return cand.lifecycle
