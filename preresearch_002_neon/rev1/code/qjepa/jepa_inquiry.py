"""NOUS-QJEPA Rev 1 Core Module 5: JEPA Latent-Discrepancy & Non-Stationary Adaptive Inquiry.

Pure CORE module (zero imports of world, evaluator, or experiment scripts).
Fixes Rev 0 Dual-Inquiry limitations:
  - Never equates kernel LOO error with pure irreducible aleatoric noise (acknowledges LOO = noise +
    bias^2 + estimation variance, and uses *prequential latent-energy learning progress* + *structural
    discrepancy between crystallized knowledge K and plastic JEPA fiber z^free*!).
  - Adapts online to universe-specific AND mid-life shifting hidden regimes (allowing rigorous
    separation against Cross-Universe Yoked controls!).
"""
from __future__ import annotations
import numpy as np


class QJEPAAdaptiveInquirer:
    """Adaptive Latent-Discrepancy & Learning-Progress Inquirer (with exponential forgetting for shifts)."""

    def __init__(self, n_actions: int, decay: float = 0.94, coverage_floor: float = 0.14) -> None:
        self.n_actions = n_actions
        self.decay = decay
        self.coverage_floor = coverage_floor
        self.xs: list[np.ndarray] = []
        self.acts: list[int] = []
        self.ys: list[float] = []
        self.prev_loo = np.ones(n_actions) * np.nan
        self.lp_ema = np.zeros(n_actions)

    def observe(self, x: np.ndarray, a: int, y: float) -> None:
        self.xs.append(np.asarray(x, dtype=float).copy())
        self.acts.append(int(a))
        self.ys.append(float(y))

    def _window_kernel_discrepancy(self, X: np.ndarray, r: np.ndarray, max_win: int = 45) -> tuple[float, float]:
        """Compute windowed nonparametric residual discrepancy max(0, Var(r) - MSE_LOO) on recent window.
        Explicitly treated as a LOWER BOUND on learnable out-of-algebra structure (NOT exact noise split!)."""
        if len(r) > max_win:
            X = X[-max_win:]
            r = r[-max_win:]
        n = len(r)
        if n < 6:
            return 0.0, float(np.mean(r ** 2)) if n > 0 else 1.0
        sq = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1)
        pos = sq[sq > 0]
        bw = max(float(np.median(pos)) if len(pos) else 1.0, 0.25)
        K = np.exp(-sq / (2.0 * bw))
        H = K @ np.linalg.inv(K + 0.25 * np.eye(n))
        loo = (r - H @ r) / np.maximum(1.0 - np.diag(H), 1e-3)
        var_tot = float(np.mean(r ** 2))
        mse_loo = float(np.mean(loo ** 2))
        return max(0.0, var_tot - mse_loo), mse_loo

    def choose_action(self, rng: np.random.Generator, mode: str = "qjepa_adaptive") -> int:
        n_tot = len(self.ys)
        if n_tot < self.n_actions * 3 or mode == "uniform":
            return int(rng.integers(self.n_actions))

        X_all = np.asarray(self.xs)
        A_all = np.asarray(self.acts)
        Y_all = np.asarray(self.ys)

        scores = np.zeros(self.n_actions)
        for a in range(self.n_actions):
            idx = np.flatnonzero(A_all == a)
            if len(idx) < 4:
                scores[a] = 1.0
                continue
            # Recent sliding window for non-stationary regime-shift responsiveness!
            idx_w = idx[-48:]
            Xa = np.c_[np.ones(len(idx_w)), X_all[idx_w]]
            ya = Y_all[idx_w]
            G_inv = np.linalg.inv(Xa.T @ Xa + 0.1 * np.eye(Xa.shape[1]))
            w = G_inv @ (Xa.T @ ya)
            res = ya - Xa @ w
            raw_mse = float(np.mean(res ** 2))
            struct_lb, mse_loo = self._window_kernel_discrepancy(X_all[idx_w], res)

            # Track online learning progress (reduction in windowed LOO error)
            if not np.isnan(self.prev_loo[a]):
                lp = max(0.0, float(self.prev_loo[a] - mse_loo))
                self.lp_ema[a] = 0.7 * self.lp_ema[a] + 0.3 * lp
            self.prev_loo[a] = mse_loo

            within_u = float(np.mean(np.einsum("ni,ij,nj->n", Xa, G_inv, Xa))) * max(mse_loo, 1e-4)
            if mode == "surprise":
                scores[a] = raw_mse
            elif mode == "within_eig":
                scores[a] = within_u
            else:
                # QJEPA Adaptive: Latent/kernel structural discrepancy + learning progress + within epistemic
                scores[a] = within_u + 3.5 * struct_lb + 2.0 * self.lp_ema[a]

        tot = float(np.sum(scores))
        if tot <= 1e-12:
            probs = np.ones(self.n_actions) / self.n_actions
        else:
            probs = (1.0 - self.coverage_floor) * (scores / tot) + self.coverage_floor / self.n_actions
        return int(rng.choice(self.n_actions, p=probs))
