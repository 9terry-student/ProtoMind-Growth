r"""NOUS-QOL Core Module 5: Unified Dual-Uncertainty Active Scientific Inquiry.

Pure CORE module (zero imports of world, evaluator, or experiment scripts).
Resolves the R008 (KFV works) vs R009-R012 (within-set EIG fails) paradox by unifying:
  1. Within-Algebra Epistemic Uncertainty I_within(a; A_K)  (parametric variance / candidate disagreement)
  2. NSKE-Denoised Out-of-Algebra Structured Residual U_out(a; R_perp \ A_K)
       = max(0, E[hat{r}_R(x, a)^2] - sigma_aleatoric^2(a))
     estimated via cross-validated nonparametric residual predictor vs within-bin replicate/neighbor noise!
     Crucially: pure high-noise distractor regimes have large raw error BUT near-zero REDUCIBLE
     structured residual (R_perp cannot predict noise!), so Dual-Inquiry avoids the curiosity trap!
  3. Coverage Floor (1 - eta) pi_inq + eta pi_uniform (preventing R009 X3 covariate shift).
  4. NSKE Optimal Stopping when reducible residual and candidate uncertainty drop below tolerance.
"""
from __future__ import annotations
import math
import numpy as np


class DualUncertaintyInquirer:
    """Closed-form Dual-Uncertainty Active Scientific Inquirer over discrete regimes/actions."""

    def __init__(
        self,
        n_actions: int,
        d_obs: int,
        beta_out: float = 2.5,
        coverage_floor: float = 0.15,
        stop_tol: float = 0.015,
    ) -> None:
        self.n_actions = n_actions
        self.d_obs = d_obs
        self.beta_out = beta_out
        self.coverage_floor = coverage_floor
        self.stop_tol = stop_tol
        self.xs: list[np.ndarray] = []
        self.actions: list[int] = []
        self.ys: list[float] = []
        self.stopped: bool = False

    def observe(self, x: np.ndarray, a: int, y: float) -> None:
        self.xs.append(np.asarray(x, dtype=float).copy())
        self.actions.append(int(a))
        self.ys.append(float(y))

    def _fit_algebraic_linear(self, X: np.ndarray, y: np.ndarray, lam: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
        p = X.shape[1]
        G_inv = np.linalg.inv(X.T @ X + lam * np.eye(p))
        w = G_inv @ (X.T @ y)
        return w, G_inv

    def _estimate_reducible_residual_and_noise(self, X: np.ndarray, r: np.ndarray) -> tuple[float, float]:
        """NSKE Noise-Structure Separation for out-of-algebra residual r = y - y_hat_algebraic.

        Uses a nonparametric RBF kernel ridge residual predictor R_perp with exact Leave-One-Out (LOO)
        hat-matrix formula (closed-form, O(n^3) for small n):
          - Total residual variance: Var_tot = mean(r^2)
          - LOO MSE of R_perp: MSE_loo = mean(((r - K alpha) / (1 - diag(H)))^2)
          - Estimated REDUCIBLE structured residual = max(0, Var_tot - MSE_loo)!
          - Estimated ALEATORIC noise floor = MSE_loo!
        Notice: on pure unpredictable white noise, MSE_loo >= Var_tot, so reducible_struct == 0!
        On hidden nonlinear/multiplicative structure, R_perp predicts it, so Var_tot - MSE_loo > 0!
        """
        n = len(r)
        if n < 6:
            return 0.0, float(np.mean(r ** 2)) if n > 0 else 1.0
        sq = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1)
        med = float(np.median(sq[sq > 0])) if np.any(sq > 0) else 1.0
        bw = max(med, 0.25)
        K = np.exp(-sq / (2.0 * bw))
        lam = 0.25
        A_inv = np.linalg.inv(K + lam * np.eye(n))
        H = K @ A_inv
        r_hat = H @ r
        denom = np.maximum(1.0 - np.diag(H), 1e-3)
        loo_err = (r - r_hat) / denom
        var_tot = float(np.mean(r ** 2))
        mse_loo = float(np.mean(loo_err ** 2))
        # Reducible structured signal strictly beyond current algebra, noise-floor subtracted!
        reducible = max(0.0, var_tot - mse_loo)
        return reducible, mse_loo

    def action_scores(self, mode: str = "dual") -> dict:
        """Compute per-action inquiry scores under mode in {'dual', 'within_eig', 'surprise', 'uniform'}."""
        n_tot = len(self.ys)
        if n_tot < self.n_actions * 3 or mode == "uniform":
            return dict(scores=np.ones(self.n_actions) / self.n_actions, reducible=np.zeros(self.n_actions), should_stop=False)

        X_all = np.asarray(self.xs)
        A_all = np.asarray(self.actions)
        Y_all = np.asarray(self.ys)

        within_u = np.zeros(self.n_actions)
        out_u = np.zeros(self.n_actions)
        raw_err = np.zeros(self.n_actions)

        for a in range(self.n_actions):
            idx = np.flatnonzero(A_all == a)
            if len(idx) < 4:
                within_u[a] = 1.0
                out_u[a] = 1.0
                raw_err[a] = 1.0
                continue
            Xa = np.c_[np.ones(len(idx)), X_all[idx]]
            ya = Y_all[idx]
            w, G_inv = self._fit_algebraic_linear(Xa, ya, lam=0.1)
            res = ya - Xa @ w
            raw_mse = float(np.mean(res ** 2))
            raw_err[a] = raw_mse

            # Within-algebra epistemic uncertainty: trace of parameter posterior variance * sigma2_est
            # = predictive variance of linear algebraic model at typical input
            reducible, noise_est = self._estimate_reducible_residual_and_noise(X_all[idx], res)
            epistemic_lin = float(np.mean(np.einsum("ni,ij,nj->n", Xa, G_inv, Xa))) * max(noise_est, 1e-4)
            within_u[a] = epistemic_lin
            out_u[a] = reducible

        if mode == "within_eig":
            raw_scores = within_u
        elif mode == "surprise":
            raw_scores = raw_err
        else:
            # Dual-Uncertainty: Within-Algebra Epistemic + NSKE-Denoised Out-of-Algebra Structured Residual!
            raw_scores = within_u + self.beta_out * out_u

        # Check NSKE optimal stopping condition (only after sufficient minimum exploration)
        should_stop = bool(n_tot >= self.n_actions * 12 and np.max(within_u) < self.stop_tol and np.max(out_u) < self.stop_tol)
        if np.sum(raw_scores) <= 1e-12:
            probs = np.ones(self.n_actions) / self.n_actions
        else:
            # Softmax-like proportional allocation with coverage floor to prevent covariate shift!
            p_inq = raw_scores / np.sum(raw_scores)
            probs = (1.0 - self.coverage_floor) * p_inq + self.coverage_floor * (1.0 / self.n_actions)
        return dict(scores=probs, within_u=within_u, reducible=out_u, raw_err=raw_err, should_stop=should_stop)

    def choose_action(self, rng: np.random.Generator, mode: str = "dual") -> tuple[int, dict]:
        info = self.action_scores(mode=mode)
        if mode == "dual" and info["should_stop"]:
            self.stopped = True
        a = int(rng.choice(self.n_actions, p=info["scores"]))
        return a, info
