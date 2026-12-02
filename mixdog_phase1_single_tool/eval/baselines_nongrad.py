"""EVALUATOR_ONLY / Matched Non-Gradient Baselines & Ablations for P1ST-001.

Includes:
1. DirectKernelPredictor: strong direct supervised kernel ridge 1-step predictor in raw x-space
   (same GeneralRKHSFeatureMap capacity as CO-JEPA, rolled out autoregressively).
2. StandardSpectralJEPA: COJEPALearner(mode="standard_jepa") — whitened variance denominator.
3. AblationNullOnlyCOJEPA: COJEPALearner(mode="null_only") — drops S_no_state (action-echo test).
4. AblationUnconstrainedCausalJEPA: keeps CO-JEPA's causal-persistent V_+ subspace and 1D coordinate,
   but replaces rigid affine operators with unconstrained nonlinear 1D RBF predictors per action
   (tests T1a/C1 operator rigidity vs nonlinear black-box predictor).
5. OracleCanonicalModel (EVALUATOR_ONLY): exact access to true u(s) and true (gamma_a, delta_a).
"""

from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np

from mixdog_phase1_single_tool.core.co_jepa_acor import (
    COJEPALearner,
    GeneralRKHSFeatureMap,
    _extract_transitions,
)
from mixdog_phase1_single_tool.core.types import EpisodeBatch


class DirectKernelPredictor:
    """Strong direct supervised kernel ridge 1-step predictor x_{t+1} = f_a(x_t)."""

    def __init__(
        self,
        n_landmarks: int = 48,
        max_pca_dim: int = 40,
        reg_grid: Tuple[float, ...] = (1e-3, 1e-2, 1e-1),
        seed: int = 0,
    ) -> None:
        self.n_landmarks = n_landmarks
        self.max_pca_dim = max_pca_dim
        self.reg_grid = reg_grid
        self.seed = seed
        self.fmap_: Optional[GeneralRKHSFeatureMap] = None
        self.weights_: List[np.ndarray] = []
        self.biases_: List[np.ndarray] = []
        self.n_actions_: int = 0
        self.selected_reg_: float = 1e-2

    def fit(self, episodes: EpisodeBatch) -> None:
        rng = np.random.default_rng(self.seed)
        self.n_actions_ = episodes.n_actions
        n_ep = episodes.n_episodes
        perm = rng.permutation(n_ep)
        # Match CO-JEPA's exact 60% train / 20% select episode budget (20% untouched)
        n_tr = max(6, int(round(0.60 * n_ep)))
        n_val = max(3, int(round(0.20 * n_ep)))
        if n_tr + n_val >= n_ep:
            n_tr = n_ep - 6
            n_val = 3
        ep_tr = episodes.slice_episodes(perm[:n_tr])
        ep_val = episodes.slice_episodes(perm[n_tr : n_tr + n_val])

        x0_tr, a_tr, x1_tr = _extract_transitions(ep_tr)
        x0_val, a_val, x1_val = _extract_transitions(ep_val)

        fmap = GeneralRKHSFeatureMap(
            n_landmarks=self.n_landmarks, max_pca_dim=self.max_pca_dim
        )
        ok = fmap.fit(ep_tr.obs.reshape(-1, ep_tr.obs_dim), rng)
        if not ok:
            raise RuntimeError("DirectKernelPredictor: degenerate observations")
        self.fmap_ = fmap

        psi0_tr = fmap.transform(x0_tr)
        psi0_val = fmap.transform(x0_val)
        p = psi0_tr.shape[1]

        best_mse = float("inf")
        best_wb: Optional[Tuple[List[np.ndarray], List[np.ndarray], float]] = None

        for reg in self.reg_grid:
            ws, bs = [], []
            sq_err = 0.0
            for a in range(self.n_actions_):
                m_tr = a_tr == a
                p0 = psi0_tr[m_tr]
                y1 = x1_tr[m_tr]
                p0_m = np.mean(p0, axis=0)
                y1_m = np.mean(y1, axis=0)
                p0_c = p0 - p0_m
                y1_c = y1 - y1_m
                gram = (p0_c.T @ p0_c) / float(p0.shape[0]) + reg * np.eye(p)
                w_a = np.linalg.solve(gram, (p0_c.T @ y1_c) / float(p0.shape[0]))
                b_a = y1_m - p0_m @ w_a
                ws.append(w_a)
                bs.append(b_a)

                m_val = a_val == a
                if np.any(m_val):
                    pred = psi0_val[m_val] @ w_a + b_a
                    sq_err += float(np.sum((x1_val[m_val] - pred) ** 2))
            mse = sq_err / float(x1_val.size)
            if mse < best_mse:
                best_mse = mse
                best_wb = (ws, bs, reg)

        assert best_wb is not None
        self.weights_, self.biases_, self.selected_reg_ = best_wb

    def predict_step(self, x: np.ndarray, actions: np.ndarray) -> np.ndarray:
        assert self.fmap_ is not None
        psi = self.fmap_.transform(x)
        out = np.empty_like(x)
        for a in range(self.n_actions_):
            mask = actions == a
            if np.any(mask):
                out[mask] = psi[mask] @ self.weights_[a] + self.biases_[a]
        return out

    def rollout_obs(self, x0: np.ndarray, action_seqs: np.ndarray) -> np.ndarray:
        x = x0.copy()
        for step in range(action_seqs.shape[1]):
            x = self.predict_step(x, action_seqs[:, step])
        return x


class AblationUnconstrainedCausalJEPA:
    """Ablation: T1a non-affine gauge witness + unconstrained 1D RBF predictors.

    Concretely, takes CO-JEPA's learned coordinate z, applies the strictly monotone analytic
    T1a/C1 diffeomorphic gauge warp g(z) = standardize(z + 0.4 * z^3) (a zero-loss gauge witness
    admissible whenever predictors are unconstrained), and fits unconstrained 1D RBF kernel
    predictors P_a(z_tilde) per seen action on the exact same 60% D_train episodes.

    - In H4, rollout_latent() tests multi-step composition of the fitted unconstrained 1D RBF
      predictors in this warped gauge, scored with the exact analytic inverse unwarp() so
      readout error is < 1e-12 even on extrapolated 8-step endpoints.
    - In H6, infer_operator_two_pairs() tests 2-pair unseen-action transfer under the T1a
      non-affine gauge witness (does not use seen-action RBF weights; isolates T1a gauge
      rigidity with exact analytic inverse readout).
    """

    def __init__(self, n_centers: int = 16, reg: float = 1e-3, seed: int = 0) -> None:
        self.n_centers = n_centers
        self.reg = reg
        self.seed = seed
        self.base_cojepa_: Optional[COJEPALearner] = None
        self.warp_mean_: float = 0.0
        self.warp_std_: float = 1.0
        self.centers_: Optional[np.ndarray] = None
        self.bw_: float = 0.8
        self.pred_weights_: List[np.ndarray] = []
        self.n_actions_: int = 0

    def _warp(self, z: np.ndarray) -> np.ndarray:
        g = z + 0.4 * (z ** 3)
        return (g - self.warp_mean_) / self.warp_std_

    def unwarp(self, z_tilde: np.ndarray) -> np.ndarray:
        """Exact analytic Cardano inverse + 2 Newton polish steps on all of R (error < 1e-13).

        Solves 0.4 * z^3 + z - y = 0 where y = warp_mean_ + warp_std_ * z_tilde.
        Since f'(z) = 1.2 * z^2 + 1 >= 1 everywhere, 2 Newton steps from the Cardano seed
        eliminate small-y floating-point cancellation to float64 machine precision.
        """
        zt = np.asarray(z_tilde, dtype=np.float64)
        y = self.warp_mean_ + self.warp_std_ * zt
        half_q = -1.25 * y
        disc = np.sqrt(half_q * half_q + (2.5 / 3.0) ** 3)
        z = np.cbrt(-half_q + disc) + np.cbrt(-half_q - disc)
        for _ in range(2):
            res = 0.4 * (z ** 3) + z - y
            deriv = 1.2 * (z ** 2) + 1.0
            z = z - res / deriv
        return z

    def _rbf_1d(self, z: np.ndarray) -> np.ndarray:
        assert self.centers_ is not None
        diff = z[:, None] - self.centers_[None, :]
        phi = np.exp(-0.5 * (diff / self.bw_) ** 2)
        return np.concatenate([np.ones((z.shape[0], 1)), z[:, None], phi], axis=1)

    def fit(self, episodes: EpisodeBatch, base_cojepa: COJEPALearner) -> None:
        self.base_cojepa_ = base_cojepa
        self.n_actions_ = episodes.n_actions
        # Match CO-JEPA's exact 60% D_train episode slice (never touch D_select or D_cert)
        if base_cojepa.train_ep_indices_ is not None:
            ep_tr = episodes.slice_episodes(base_cojepa.train_ep_indices_)
        else:
            n_tr = max(6, int(round(0.60 * episodes.n_episodes)))
            ep_tr = episodes.slice_episodes(np.arange(n_tr))
        x0, act, x1 = _extract_transitions(ep_tr)
        z0_raw = base_cojepa.encode(x0)
        g0 = z0_raw + 0.4 * (z0_raw ** 3)
        self.warp_mean_ = float(np.mean(g0))
        self.warp_std_ = max(float(np.std(g0)), 1e-6)

        z0 = self._warp(z0_raw)
        z1 = self._warp(base_cojepa.encode(x1))
        lo, hi = float(np.percentile(z0, 2)), float(np.percentile(z0, 98))
        self.centers_ = np.linspace(lo, hi, self.n_centers)
        self.bw_ = max(0.35, (hi - lo) / float(max(self.n_centers - 1, 1)) * 1.5)

        phi0 = self._rbf_1d(z0)
        d = phi0.shape[1]
        self.pred_weights_ = []
        for a in range(self.n_actions_):
            mask = act == a
            pa = phi0[mask]
            ya = z1[mask]
            gram = (pa.T @ pa) / float(pa.shape[0]) + self.reg * np.eye(d)
            w_a = np.linalg.solve(gram, (pa.T @ ya) / float(pa.shape[0]))
            self.pred_weights_.append(w_a)

    def encode(self, x: np.ndarray) -> np.ndarray:
        assert self.base_cojepa_ is not None
        return self._warp(self.base_cojepa_.encode(x))

    def infer_operator_two_pairs(
        self,
        x0_a: np.ndarray,
        x1_a: np.ndarray,
        x0_b: np.ndarray,
        x1_b: np.ndarray,
        min_sep: float = 0.15,
    ):
        """Infers 2-pair affine transfer in warped latent space (tests T1a non-affine gauge)."""
        from mixdog_phase1_single_tool.core.types import AffineOperator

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

    def rollout_latent(self, x0: np.ndarray, action_seqs: np.ndarray) -> np.ndarray:
        z = self.encode(x0)
        for step in range(action_seqs.shape[1]):
            a_step = action_seqs[:, step]
            z_next = np.empty_like(z)
            phi = self._rbf_1d(z)
            for a in range(self.n_actions_):
                mask = a_step == a
                if np.any(mask):
                    z_next[mask] = phi[mask] @ self.pred_weights_[a]
            z = z_next
        return z
