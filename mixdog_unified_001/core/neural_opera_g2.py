"""NOUS-OPERA G-MIXDOG-02 Neural Core: Exact Unit-Energy Innovation, Factored Readouts & Lease-Gated Ownership.

Strict P0 boundary: core/ MUST NEVER import from eval/ or any external world/evaluator module.

Designed from first principles to resolve ALL P1/P2/P3 defects audited in G-MIXDOG-01:
1. Symmetric (O_t, A_t) information boundary: ZERO evaluator context_ids accepted anywhere.
2. Zero target-era leakage in operator calibration: EnergyMatchedOperatorBank calibrates gating,
   BMA weights, and shrinkage-whitening strictly on held-out Prior Era observables.
3. Exact output-RMS + unit-innovation-energy matching:
   - RandomOp matches Full's empirical output RMS on Prior-Val to < 1e-6 (eliminating the 5% output collapse).
   - EVERY JEPA arm (Full, RandomOp-Matched, Passive) uses its own shrinkage whitening (cond <= 10)
     and scalar energy normalization so E[||r_unit||^2] / d_target == 1.000 identically across all arms!
   - Eliminates the ~10x effective tilt-loss confound in both G2-H1 and G2-H2.
4. Factored readout decoupling (Directive §4):
   - Probe A: Fixed-ridge 14D full-code readout (dimension & prior held constant).
   - Probe B: Fixed-ridge 4D innovation readout (pure 4D innovation comparison).
   - Probe C: Exact Finite-Sample Bayesian Marginal-Likelihood Slab+Innovation Readout
     (integrates out all 14 linear weights analytically; only 2 block variance parameters
     tau_slab^2, tau_innov^2 + noise sigma^2 — zero asymptotic BIC p/n breakdown!).
5. Complete gradient ownership with active tilt module:
   - Active predictive-space tilt head (`op_tilt_0`) trained under its own optimizer on detached
     `base_prediction` against observable `phi(future)` transitions (intentionally decoupled from
     downstream readout coordinates so `y_hat` and factored readouts depend only on `action/passive/residual`).
   - `verify_gradient_ownership()` audits y->shared, tilt->shared, AND tilt->y = 0.0.
6. Single pre-commit authority enforcement:
   - Every optimizer.step() MUST pass a live `ActiveLease` from `core.gradient_ledger.GradientAuthorityLedger`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from .falsification import ThreeZonePredictiveGate
from .gradient_ledger import ActiveLease, require_active_lease
from .types import DecisionZone, GradientAuthorizationError


@dataclass(frozen=True)
class OperaG2Outputs:
    base_prediction: torch.Tensor
    h_mean: torch.Tensor
    residual_prediction: torch.Tensor
    tilt_total: torch.Tensor
    prediction: torch.Tensor
    latent: torch.Tensor
    action_coords: torch.Tensor
    passive_coords: torch.Tensor
    residual_coords: torch.Tensor
    y_hat: torch.Tensor


@dataclass(frozen=True)
class G2OwnershipAudit:
    ok: bool
    max_y_to_shared_grad: float
    max_tilt_to_shared_grad: float
    max_tilt_to_y_grad: float
    active_tilt_count: int
    unowned_parameters: Tuple[str, ...]
    multiply_owned_parameters: Tuple[str, ...]


@dataclass(frozen=True)
class MarginalLikelihoodFit:
    w_full: np.ndarray          # (d_base + d_innov, d_y)
    bias: np.ndarray            # (d_y,)
    tau_slab_sq: float
    tau_innov_sq: float
    noise_var: float
    log_marginal_likelihood: float
    innov_prior_share: float    # tau_innov_sq / (tau_slab_sq + tau_innov_sq)


def _fit_shrinkage_whitener(residuals: np.ndarray, max_cond: float = 10.0) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute mean and SPD whitening matrix L with guaranteed condition number <= max_cond."""
    mean = np.mean(residuals, axis=0)
    centered = residuals - mean
    cov = (centered.T @ centered) / max(residuals.shape[0], 1)
    d = cov.shape[0]
    tr_scale = float(np.trace(cov)) / max(d, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 1e-8)
    # Find minimum isotropic shrinkage delta >= 0 such that (lam_max + delta)/(lam_min + delta) <= max_cond
    lam_max = float(eigvals[-1])
    lam_min = float(eigvals[0])
    if lam_max / max(lam_min, 1e-12) <= max_cond:
        delta = 0.0
    else:
        delta = (lam_max - max_cond * lam_min) / max(max_cond - 1.0, 1e-6)
    delta = max(delta, 1e-4 * max(tr_scale, 1e-6))
    shrunk_vals = eigvals + delta
    cond_actual = float(shrunk_vals[-1] / shrunk_vals[0])
    whiten = eigvecs @ np.diag(1.0 / np.sqrt(shrunk_vals)) @ eigvecs.T
    return mean.astype(np.float32), whiten.astype(np.float32), cond_actual


class EnergyMatchedOperatorBank:
    """Observable-only non-gradient operator bank with Prior-Era calibration and exact energy matching.

    Crucial boundary rule: calibration (gating, BMA weights, shrinkage whitening) uses ONLY
    Prior-Era observables — ZERO target-era validation data is ever consumed here.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        target_dim: int,
        n_rff: int = 64,
        rff_scale: float = 0.45,
        max_whiten_cond: float = 10.0,
        seed: int = 0,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.target_dim = int(target_dim)
        self.n_rff = int(n_rff)
        self.max_whiten_cond = float(max_whiten_cond)
        rng = np.random.default_rng(seed)
        self._rff_w = rng.normal(0.0, rff_scale, size=(obs_dim + action_dim, n_rff))
        self._rff_b = rng.uniform(0.0, 2.0 * np.pi, size=(n_rff,))
        self.operators: Dict[str, np.ndarray] = {}
        self.weights: Dict[str, float] = {}
        self.statuses: Dict[str, str] = {}
        self.residual_mean: np.ndarray = np.zeros(target_dim, dtype=np.float32)
        self.whiten_matrix: np.ndarray = np.eye(target_dim, dtype=np.float32)
        self.whiten_condition_number: float = 1.0
        self.unit_energy_scale: float = 1.0

    def _features(self, obs: np.ndarray, action: np.ndarray) -> np.ndarray:
        x = np.concatenate([obs, action], axis=-1)
        rff = np.cos(x @ self._rff_w + self._rff_b) * np.sqrt(2.0 / self.n_rff)
        ones = np.ones((x.shape[0], 1), dtype=np.float64)
        return np.concatenate([x, rff, ones], axis=-1)

    def fit_and_add_operator(
        self,
        op_id: str,
        obs: np.ndarray,
        action: np.ndarray,
        target: np.ndarray,
        ridge_grid: Sequence[float] = (0.1, 0.5, 2.0, 8.0),
    ) -> float:
        Z = self._features(obs, action)
        n, p = Z.shape
        mid = n // 2
        best_lam, best_mse = ridge_grid[0], float("inf")
        eye = np.eye(p)
        eye[-1, -1] = 1e-6
        for lam in ridge_grid:
            W1 = np.linalg.solve(Z[:mid].T @ Z[:mid] + lam * eye, Z[:mid].T @ target[:mid])
            W2 = np.linalg.solve(Z[mid:].T @ Z[mid:] + lam * eye, Z[mid:].T @ target[mid:])
            mse = 0.5 * (
                float(np.mean((Z[mid:] @ W1 - target[mid:]) ** 2))
                + float(np.mean((Z[:mid] @ W2 - target[:mid]) ** 2))
            )
            if mse < best_mse:
                best_mse = mse
                best_lam = lam
        W_full = np.linalg.solve(Z.T @ Z + best_lam * eye, Z.T @ target)
        self.operators[op_id] = W_full
        self.statuses[op_id] = "PENDING"
        self.weights[op_id] = 0.0
        return best_mse

    def inject_external_operator(self, op_id: str, W: np.ndarray) -> None:
        self.operators[op_id] = np.asarray(W, dtype=np.float64).copy()
        self.statuses[op_id] = "PENDING"
        self.weights[op_id] = 0.0

    def _fit_whitening_from_residuals(self, res: np.ndarray) -> None:
        mean, whiten, cond = _fit_shrinkage_whitener(res, max_cond=self.max_whiten_cond)
        w_res = (res - mean) @ whiten
        rms = float(np.sqrt(max(float(np.mean(w_res ** 2)), 1e-12)))
        self.residual_mean = mean
        self.whiten_matrix = whiten
        self.whiten_condition_number = cond
        self.unit_energy_scale = float(1.0 / rms)

    def calibrate_on_prior_val(
        self,
        obs_val: np.ndarray,
        action_val: np.ndarray,
        target_val: np.ndarray,
        eps_tol: float = 0.15,
        peer_eps_tol: float = 0.25,
        alpha: float = 0.01,
        enforce_gate: bool = True,
    ) -> Dict[str, str]:
        """Gate operators via ThreeZonePredictiveGate and calibrate shrinkage-whitening on Prior-Era Val ONLY."""
        Z = self._features(obs_val, action_val)
        Y = np.asarray(target_val, dtype=np.float64)
        n = Y.shape[0]
        y_flat = Y.reshape(n, -1)
        null_mse = float(np.mean(y_flat ** 2))
        n_chunks = max(min(n // 8, 20), 4)
        chunk_sz = max(n // n_chunks, 1)
        err_null_all = np.mean(y_flat ** 2, axis=1)

        active_mses: Dict[str, float] = {}
        preds_cache: Dict[str, np.ndarray] = {}

        # Stage 1: Screen every operator against null zero predictor via ThreeZonePredictiveGate
        for op_id, W in self.operators.items():
            pred = Z @ W
            preds_cache[op_id] = pred
            p_flat = pred.reshape(n, -1)
            mse = float(np.mean((p_flat - y_flat) ** 2))
            if not enforce_gate:
                self.statuses[op_id] = "FORCED_ACTIVE_CONTROL"
                active_mses[op_id] = mse
                continue
            eps_val = float(np.sqrt(max(eps_tol * max(null_mse, 1e-6), 1e-6)))
            gate = ThreeZonePredictiveGate(eps=eps_val, alpha=alpha)
            zone = DecisionZone.REFINE
            err_op_all = np.mean((p_flat - y_flat) ** 2, axis=1)
            for c in range(n_chunks):
                sl = slice(c * chunk_sz, (c + 1) * chunk_sz)
                excess = np.maximum(err_op_all[sl] - err_null_all[sl], 0.0)
                rep = gate.update(
                    pred_law_probe=np.sqrt(excess),
                    pred_ref_probe=np.zeros_like(excess),
                    step=c + 1,
                    ref_noise_var=0.0,
                    evidence_id=f"{op_id}:null_chunk_{c}",
                )
                zone = rep.zone
                if zone == DecisionZone.FALSIFY:
                    break
            if zone == DecisionZone.FALSIFY or mse > null_mse * (1.0 + eps_tol):
                self.statuses[op_id] = "QUARANTINED"
                self.weights[op_id] = 0.0
            else:
                self.statuses[op_id] = "ACTIVE"
                active_mses[op_id] = mse

        # Stage 2: Peer discrepancy screen against best active operator (catches subtle poisons)
        if enforce_gate and len(active_mses) >= 2 and peer_eps_tol > 0.0:
            best_op = min(active_mses, key=lambda k: active_mses[k])
            best_mse = active_mses[best_op]
            best_err_all = np.mean((preds_cache[best_op].reshape(n, -1) - y_flat) ** 2, axis=1)
            eps_peer = float(np.sqrt(max(peer_eps_tol * max(best_mse, 1e-6), 1e-6)))
            for op_id in list(active_mses.keys()):
                if op_id == best_op:
                    continue
                err_op_all = np.mean((preds_cache[op_id].reshape(n, -1) - y_flat) ** 2, axis=1)
                gate_p = ThreeZonePredictiveGate(eps=eps_peer, alpha=alpha)
                zone_p = DecisionZone.REFINE
                for c in range(n_chunks):
                    sl = slice(c * chunk_sz, (c + 1) * chunk_sz)
                    excess_p = np.maximum(err_op_all[sl] - best_err_all[sl], 0.0)
                    rep_p = gate_p.update(
                        pred_law_probe=np.sqrt(excess_p),
                        pred_ref_probe=np.zeros_like(excess_p),
                        step=c + 1,
                        ref_noise_var=0.0,
                        evidence_id=f"{op_id}:peer_chunk_{c}",
                    )
                    zone_p = rep_p.zone
                    if zone_p == DecisionZone.FALSIFY:
                        break
                if zone_p == DecisionZone.FALSIFY or active_mses[op_id] > best_mse * (1.0 + peer_eps_tol):
                    self.statuses[op_id] = "QUARANTINED"
                    self.weights[op_id] = 0.0
                    active_mses.pop(op_id, None)

        if not active_mses:
            for k in self.operators:
                self.weights[k] = 0.0
        elif not enforce_gate:
            u = 1.0 / len(active_mses)
            for k in self.operators:
                self.weights[k] = u if k in active_mses else 0.0
        else:
            min_mse = min(active_mses.values())
            temp = max(0.05, 0.25 * min_mse)
            raw = {k: float(np.exp(-(m - min_mse) / temp)) for k, m in active_mses.items()}
            tot = sum(raw.values())
            for k in self.operators:
                self.weights[k] = raw[k] / tot if k in raw else 0.0

        prior_pred = self.predict(obs_val, action_val)
        self._fit_whitening_from_residuals(Y - prior_pred)
        return dict(self.statuses)

    def predict(self, obs: np.ndarray, action: np.ndarray) -> np.ndarray:
        if not self.operators or sum(self.weights.values()) <= 0.0:
            return np.zeros((obs.shape[0], self.target_dim), dtype=np.float64)
        Z = self._features(obs, action)
        out = np.zeros((obs.shape[0], self.target_dim), dtype=np.float64)
        for op_id, w in self.weights.items():
            if w > 0.0:
                out += w * (Z @ self.operators[op_id])
        return out

    def predict_torch(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            pred = self.predict(obs.detach().cpu().numpy(), action.detach().cpu().numpy())
            return torch.as_tensor(pred, dtype=obs.dtype, device=obs.device)

    def unit_energy_innovation_torch(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """Compute exact unit-energy whitened innovation target under stop-gradient.

        Applies bank's own prior-calibrated shrinkage whitening and then normalizes to exact
        per-element unit MSE (1.000000) on the provided observable stream so ALL arms receive
        identical effective tilt-loss energy under shared lambda_tilt.
        """
        with torch.no_grad():
            pred = self.predict_torch(obs, action)
            raw = target.detach() - pred
            mean = torch.as_tensor(self.residual_mean, dtype=target.dtype, device=target.device)
            W = torch.as_tensor(self.whiten_matrix, dtype=target.dtype, device=target.device)
            whitened = (raw - mean) @ W
            rms = torch.sqrt((whitened ** 2).mean().clamp_min(1e-12))
            return whitened / rms

    @staticmethod
    def passive_unit_energy_target(
        target_prior_val: torch.Tensor,
        target_stream: torch.Tensor,
        max_whiten_cond: float = 10.0,
    ) -> Tuple[torch.Tensor, float]:
        """Exact symmetric whitened unit-energy target for Passive-JEPA (zero operator subtraction)."""
        with torch.no_grad():
            mean, whiten, cond = _fit_shrinkage_whitener(
                target_prior_val.detach().cpu().numpy(), max_cond=max_whiten_cond
            )
            m_t = torch.as_tensor(mean, dtype=target_stream.dtype, device=target_stream.device)
            w_t = torch.as_tensor(whiten, dtype=target_stream.dtype, device=target_stream.device)
            whitened = (target_stream.detach() - m_t) @ w_t
            rms = torch.sqrt((whitened ** 2).mean().clamp_min(1e-12))
            return whitened / rms, cond

    def build_energy_matched_random_clone(
        self,
        obs_prior_val: np.ndarray,
        action_prior_val: np.ndarray,
        target_prior_val: np.ndarray,
        seed: int,
        enforce_gate: bool = False,
    ) -> "EnergyMatchedOperatorBank":
        """Build a wrong-knowledge random operator bank matched EXACTLY in empirical output RMS.

        Applies independent orthogonal rotations in feature space and output space (preserving
        singular spectrum) and rescales output predictions so empirical output RMS on
        (obs_prior_val, action_prior_val) matches the true bank to < 1e-6.
        """
        rng = np.random.default_rng(seed)
        clone = EnergyMatchedOperatorBank(
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            target_dim=self.target_dim,
            n_rff=self.n_rff,
            max_whiten_cond=self.max_whiten_cond,
            seed=seed,
        )
        clone._rff_w = self._rff_w.copy()
        clone._rff_b = self._rff_b.copy()
        Z_val = clone._features(obs_prior_val, action_prior_val)
        p_feat = Z_val.shape[1]

        for op_id, W in self.operators.items():
            ref_out = Z_val @ W
            ref_rms = float(np.sqrt(max(float(np.mean(ref_out ** 2)), 1e-12)))
            # Rotate non-intercept features orthogonally + rotate outputs orthogonally
            Q_f, _ = np.linalg.qr(rng.normal(size=(p_feat - 1, p_feat - 1)))
            Q_o, _ = np.linalg.qr(rng.normal(size=(self.target_dim, self.target_dim)))
            W_rand = np.zeros_like(W)
            W_rand[:-1, :] = Q_f @ W[:-1, :] @ Q_o
            W_rand[-1, :] = W[-1, :] @ Q_o
            cand_out = Z_val @ W_rand
            cand_rms = float(np.sqrt(max(float(np.mean(cand_out ** 2)), 1e-12)))
            W_rand *= ref_rms / cand_rms
            clone.operators[op_id] = W_rand

        clone.calibrate_on_prior_val(
            obs_prior_val,
            action_prior_val,
            target_prior_val,
            enforce_gate=enforce_gate,
        )
        # Final ensemble-level exact output-RMS match when operating as forced wrong-knowledge control
        if not enforce_gate:
            ref_ens = self.predict(obs_prior_val, action_prior_val)
            cand_ens = clone.predict(obs_prior_val, action_prior_val)
            ref_ens_rms = float(np.sqrt(max(float(np.mean(ref_ens ** 2)), 1e-12)))
            cand_ens_rms = float(np.sqrt(max(float(np.mean(cand_ens ** 2)), 1e-12)))
            ratio = ref_ens_rms / cand_ens_rms
            for op_id in clone.operators:
                clone.operators[op_id] = clone.operators[op_id] * ratio
            res_after = target_prior_val - clone.predict(obs_prior_val, action_prior_val)
            clone._fit_whitening_from_residuals(res_after)
        return clone


class ExactMarginalLikelihoodSlabReadout:
    """Exact finite-sample Bayesian Type-II ML Slab-Plus-Innovation linear readout.

    Integrates out all (d_base + d_innov) weights analytically via the n x n marginal covariance:
        K = sigma^2 I + tau_slab^2 Z_base Z_base^T + tau_innov^2 Z_innov Z_innov^T
    No asymptotic BIC n->inf approximation and zero p/n overfitting bias on n=24 few-shot tasks.
    Identically symmetric across all JEPA arms (Full, RandomOp-Matched, Passive).
    """

    @staticmethod
    def fit(
        z_base: np.ndarray,
        z_innov: np.ndarray,
        y: np.ndarray,
        slab_grid: Sequence[float] = (1e-4, 3e-3, 2e-2, 1e-1, 5e-1, 2.0),
        innov_grid: Sequence[float] = (1e-4, 3e-3, 2e-2, 1e-1, 5e-1, 2.0),
        noise_grid: Sequence[float] = (2e-2, 6e-2, 1.5e-1, 3.5e-1, 8e-1),
    ) -> MarginalLikelihoodFit:
        zb = np.asarray(z_base, dtype=np.float64)
        zi = np.asarray(z_innov, dtype=np.float64)
        yt = np.asarray(y, dtype=np.float64)
        if yt.ndim == 1:
            yt = yt[:, None]
        n, dy = yt.shape
        y_mean = np.mean(yt, axis=0)
        yc = yt - y_mean
        zb_mean = np.mean(zb, axis=0)
        zi_mean = np.mean(zi, axis=0)
        zbc = zb - zb_mean
        zic = zi - zi_mean

        Gb = zbc @ zbc.T
        Gi = zic @ zic.T
        eye = np.eye(n)
        const = -0.5 * n * np.log(2.0 * np.pi)

        best_lml = -float("inf")
        best_params = (0.1, 0.1, 0.15)
        for ts in slab_grid:
            for ti in innov_grid:
                G_sig = ts * Gb + ti * Gi
                for sn in noise_grid:
                    K = G_sig + sn * eye
                    try:
                        L = np.linalg.cholesky(K)
                    except np.linalg.LinAlgError:
                        continue
                    alpha = np.linalg.solve(L.T, np.linalg.solve(L, yc))
                    logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
                    lml = 0.0
                    for j in range(dy):
                        lml += const - 0.5 * (float(yc[:, j] @ alpha[:, j]) + logdet)
                    if lml > best_lml:
                        best_lml = lml
                        best_params = (float(ts), float(ti), float(sn))

        ts, ti, sn = best_params
        K = ts * Gb + ti * Gi + sn * eye
        alpha = np.linalg.solve(K, yc)
        w_b = ts * (zbc.T @ alpha)
        w_i = ti * (zic.T @ alpha)
        w_full = np.concatenate([w_b, w_i], axis=0)
        z_mean = np.concatenate([zb_mean, zi_mean], axis=0)
        bias = y_mean - z_mean @ w_full
        return MarginalLikelihoodFit(
            w_full=w_full,
            bias=bias,
            tau_slab_sq=ts,
            tau_innov_sq=ti,
            noise_var=sn,
            log_marginal_likelihood=float(best_lml),
            innov_prior_share=float(ti / max(ts + ti, 1e-12)),
        )

    @staticmethod
    def predict(fit: MarginalLikelihoodFit, z_base: np.ndarray, z_innov: np.ndarray) -> np.ndarray:
        z_all = np.concatenate([np.asarray(z_base, dtype=np.float64), np.asarray(z_innov, dtype=np.float64)], axis=-1)
        return z_all @ fit.w_full + fit.bias

    @staticmethod
    def fit_isotropic(
        z_tr: np.ndarray,
        y_tr: np.ndarray,
        tau_grid: Sequence[float] = (1e-4, 3e-3, 2e-2, 1e-1, 5e-1, 2.0),
        noise_grid: Sequence[float] = (2e-2, 6e-2, 1.5e-1, 3.5e-1, 8e-1),
    ) -> MarginalLikelihoodFit:
        """Exact finite-sample Type-II ML isotropic readout (symmetric counterpart for single-block arms like GRU)."""
        Z = np.asarray(z_tr, dtype=np.float64)
        yt = np.asarray(y_tr, dtype=np.float64)
        if yt.ndim == 1:
            yt = yt[:, None]
        n, dy = yt.shape
        y_mean = np.mean(yt, axis=0)
        yc = yt - y_mean
        z_mean = np.mean(Z, axis=0)
        Zc = Z - z_mean
        G = Zc @ Zc.T
        eye = np.eye(n)
        const = -0.5 * n * np.log(2.0 * np.pi)

        best_lml = -float("inf")
        best_params = (0.1, 0.15)
        for tau in tau_grid:
            G_sig = tau * G
            for sn in noise_grid:
                K = G_sig + sn * eye
                try:
                    L = np.linalg.cholesky(K)
                except np.linalg.LinAlgError:
                    continue
                alpha = np.linalg.solve(L.T, np.linalg.solve(L, yc))
                logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
                lml = 0.0
                for j in range(dy):
                    lml += const - 0.5 * (float(yc[:, j] @ alpha[:, j]) + logdet)
                if lml > best_lml:
                    best_lml = lml
                    best_params = (float(tau), float(sn))

        tau, sn = best_params
        K = tau * G + sn * eye
        alpha = np.linalg.solve(K, yc)
        w_full = tau * (Zc.T @ alpha)
        bias = y_mean - z_mean @ w_full
        return MarginalLikelihoodFit(
            w_full=w_full,
            bias=bias,
            tau_slab_sq=tau,
            tau_innov_sq=tau,
            noise_var=sn,
            log_marginal_likelihood=float(best_lml),
            innov_prior_share=0.5,
        )

    @staticmethod
    def predict_single(fit: MarginalLikelihoodFit, z: np.ndarray) -> np.ndarray:
        return np.asarray(z, dtype=np.float64) @ fit.w_full + fit.bias

    @staticmethod
    def standardize_pair(z_tr_full: np.ndarray, z_eval: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Standardize features strictly from observable training split statistics (zero label/test leakage)."""
        ztr = np.asarray(z_tr_full, dtype=np.float64)
        zev = np.asarray(z_eval, dtype=np.float64)
        mean = ztr.mean(axis=0, keepdims=True)
        std = np.maximum(ztr.std(axis=0, keepdims=True), 1e-2)
        return (ztr - mean) / std, (zev - mean) / std

    @staticmethod
    def fit_fixed_ridge(z_tr: np.ndarray, y_tr: np.ndarray, ridge: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        """Exact closed-form ridge regression (for factored matched-dimension Probes A & B)."""
        Z = np.asarray(z_tr, dtype=np.float64)
        Y = np.asarray(y_tr, dtype=np.float64)
        if Y.ndim == 1:
            Y = Y[:, None]
        zm = np.mean(Z, axis=0)
        ym = np.mean(Y, axis=0)
        Zc = Z - zm
        Yc = Y - ym
        eye = np.eye(Zc.shape[1]) * float(ridge)
        W = np.linalg.solve(Zc.T @ Zc + eye, Zc.T @ Yc)
        b = ym - zm @ W
        return W, b


class _PredictiveTiltHeadG2(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, target_dim: int, hidden_dim: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + action_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, target_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, action], dim=-1))


class NeuralOperaG2(nn.Module):
    """Lease-gated dual+innovation neural JEPA with active tilt ownership and zero context_ids."""

    OWNER_GROUNDED = "neural_jepa_grounded_encoder"
    OWNER_Y = "isolated_y_readout"

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        horizon: int = 3,
        y_dim: int = 1,
        phi_dim: Optional[int] = None,
        hidden_dim: int = 64,
        latent_dim: int = 32,
        action_rank: int = 4,
        passive_rank: int = 6,
        residual_rank: int = 4,
        tilt_ids: Sequence[str] = ("op_tilt_0",),
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.horizon = int(horizon)
        self.y_dim = int(y_dim)
        self.phi_dim = int(obs_dim if phi_dim is None else phi_dim)
        self.target_dim = self.horizon * self.phi_dim
        self.latent_dim = int(latent_dim)
        self.action_rank = int(action_rank)
        self.passive_rank = int(passive_rank)
        self.residual_rank = int(residual_rank)
        self.model_gradient_steps: int = 0

        gen = torch.Generator().manual_seed(int(seed))
        if phi_dim is None or phi_dim == obs_dim:
            projection = torch.eye(obs_dim)
        else:
            projection = torch.randn(obs_dim, self.phi_dim, generator=gen) / np.sqrt(obs_dim)

        with torch.random.fork_rng():
            torch.manual_seed(int(seed))
            self.encoder = nn.Sequential(
                nn.Linear(obs_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, latent_dim),
                nn.Tanh(),
            )
            self.base_intercept = nn.Linear(latent_dim, self.target_dim)
            self.base_action_map = nn.Linear(latent_dim, self.target_dim * action_dim)
            self.res_intercept = nn.Linear(latent_dim, self.target_dim)
            self.res_action_map = nn.Linear(latent_dim, self.target_dim * action_dim)
            self.tilts = nn.ModuleDict(
                {str(tid): _PredictiveTiltHeadG2(obs_dim, action_dim, self.target_dim) for tid in tilt_ids}
            )
            self.y_readout = nn.Linear(self.action_rank + self.passive_rank + self.residual_rank, self.y_dim)

        basis = torch.linalg.qr(torch.randn(self.target_dim, self.target_dim, generator=gen))[0]
        res_basis = torch.linalg.qr(torch.randn(self.target_dim, self.target_dim, generator=gen))[0]
        self.register_buffer("phi_projection", projection)
        self.register_buffer("action_mean", torch.zeros(self.action_dim))
        self.register_buffer("target_mean", torch.zeros(self.target_dim))
        self.register_buffer("residual_mean", torch.zeros(self.target_dim))
        self.register_buffer("action_basis", basis[:, : self.action_rank].clone())
        self.register_buffer("passive_basis", basis[:, self.action_rank : self.action_rank + self.passive_rank].clone())
        self.register_buffer("residual_basis", res_basis[:, : self.residual_rank].clone())
        self.register_buffer("action_coord_std", torch.ones(self.action_rank))
        self.register_buffer("passive_coord_std", torch.ones(self.passive_rank))
        self.register_buffer("residual_coord_std", torch.ones(self.residual_rank))

    def phi(self, future_obs: torch.Tensor) -> torch.Tensor:
        if future_obs.ndim != 3 or future_obs.shape[1] != self.horizon or future_obs.shape[2] != self.obs_dim:
            raise ValueError(
                f"future_obs must have shape (batch, {self.horizon}, {self.obs_dim}), got {tuple(future_obs.shape)}"
            )
        return (future_obs @ self.phi_projection).reshape(future_obs.shape[0], self.target_dim)

    def _affine_predict(
        self,
        h: torch.Tensor,
        action: torch.Tensor,
        intercept_layer: nn.Linear,
        action_layer: nn.Linear,
    ) -> torch.Tensor:
        g = intercept_layer(h)
        B = action_layer(h).reshape(h.shape[0], self.target_dim, self.action_dim)
        return g + torch.bmm(B, action.unsqueeze(-1)).squeeze(-1)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> OperaG2Outputs:
        h = self.encoder(obs)
        base = self._affine_predict(h, action, self.base_intercept, self.base_action_map)
        a_mean = self.action_mean.expand(obs.shape[0], -1)
        h_mean = self._affine_predict(h, a_mean, self.base_intercept, self.base_action_map)
        res_pred = self._affine_predict(h, action, self.res_intercept, self.res_action_map)
        action_coords = ((base - self.target_mean) @ self.action_basis) / self.action_coord_std
        passive_coords = ((h_mean - self.target_mean) @ self.passive_basis) / self.passive_coord_std
        residual_coords = ((res_pred - self.residual_mean) @ self.residual_basis) / self.residual_coord_std
        code_det = torch.cat([action_coords, passive_coords, residual_coords], dim=-1).detach()
        tilt_total = torch.zeros_like(base)
        for tilt in self.tilts.values():
            tilt_total = tilt_total + tilt(obs, action)
        return OperaG2Outputs(
            base_prediction=base,
            h_mean=h_mean,
            residual_prediction=res_pred,
            tilt_total=tilt_total,
            prediction=base.detach() + tilt_total,
            latent=h,
            action_coords=action_coords,
            passive_coords=passive_coords,
            residual_coords=residual_coords,
            y_hat=self.y_readout(code_det),
        )

    @torch.no_grad()
    def refresh_subspaces(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        future: torch.Tensor,
    ) -> Dict[str, float]:
        """Exact closed-form O(n) subspace calibration strictly under torch.no_grad()."""
        n = obs.shape[0]
        a_mean = action.mean(dim=0)
        self.action_mean.copy_(a_mean)
        out = self.forward(obs, action)
        base_all = out.base_prediction
        h_mean_all = out.h_mean
        res_all = out.residual_prediction
        self.target_mean.copy_(base_all.mean(dim=0))
        self.residual_mean.copy_(res_all.mean(dim=0))

        act_diff = base_all - h_mean_all
        C_act = (act_diff.T @ act_diff) / max(n, 1)
        eig_a, U_a = torch.linalg.eigh(C_act)
        idx_a = torch.argsort(eig_a, descending=True)
        u_act = U_a[:, idx_a[: self.action_rank]]

        passive_centered = h_mean_all - self.target_mean
        proj_orth = passive_centered - (passive_centered @ u_act) @ u_act.T
        C_pass = (proj_orth.T @ proj_orth) / max(n, 1)
        eig_p, U_p = torch.linalg.eigh(C_pass)
        idx_p = torch.argsort(eig_p, descending=True)
        u_pass = U_p[:, idx_p[: self.passive_rank]]

        res_c = res_all - self.residual_mean
        C_res = (res_c.T @ res_c) / max(n, 1)
        eig_r, U_r = torch.linalg.eigh(C_res)
        idx_r = torch.argsort(eig_r, descending=True)
        u_res = U_r[:, idx_r[: self.residual_rank]]

        self.action_basis.copy_(u_act)
        self.passive_basis.copy_(u_pass)
        self.residual_basis.copy_(u_res)

        act_raw = (base_all - self.target_mean) @ u_act
        pass_raw = (h_mean_all - self.target_mean) @ u_pass
        res_raw = (res_all - self.residual_mean) @ u_res
        self.action_coord_std.copy_(act_raw.std(dim=0, unbiased=False).clamp_min(1e-2))
        self.passive_coord_std.copy_(pass_raw.std(dim=0, unbiased=False).clamp_min(1e-2))
        self.residual_coord_std.copy_(res_raw.std(dim=0, unbiased=False).clamp_min(1e-2))
        return {
            "action_energy_captured": float(eig_a[idx_a[: self.action_rank]].clamp_min(0).sum() / eig_a.clamp_min(0).sum().clamp_min(1e-8)),
            "passive_variance_captured": float(eig_p[idx_p[: self.passive_rank]].clamp_min(0).sum() / eig_p.clamp_min(0).sum().clamp_min(1e-8)),
            "residual_variance_captured": float(eig_r[idx_r[: self.residual_rank]].clamp_min(0).sum() / eig_r.clamp_min(0).sum().clamp_min(1e-8)),
        }

    def parameter_ownership(self) -> Dict[str, List[str]]:
        owners: Dict[str, List[str]] = {
            self.OWNER_GROUNDED: [
                *[f"encoder.{n}" for n, _ in self.encoder.named_parameters()],
                *[f"base_intercept.{n}" for n, _ in self.base_intercept.named_parameters()],
                *[f"base_action_map.{n}" for n, _ in self.base_action_map.named_parameters()],
                *[f"res_intercept.{n}" for n, _ in self.res_intercept.named_parameters()],
                *[f"res_action_map.{n}" for n, _ in self.res_action_map.named_parameters()],
            ],
            self.OWNER_Y: [f"y_readout.{n}" for n, _ in self.y_readout.named_parameters()],
        }
        for tid, mod in self.tilts.items():
            owners[f"tilt:{tid}"] = [f"tilts.{tid}.{n}" for n, _ in mod.named_parameters()]
        return owners

    def shared_grounded_parameters(self) -> List[nn.Parameter]:
        return (
            list(self.encoder.parameters())
            + list(self.base_intercept.parameters())
            + list(self.base_action_map.parameters())
            + list(self.res_intercept.parameters())
            + list(self.res_action_map.parameters())
        )

    def tilt_parameters(self) -> List[nn.Parameter]:
        return [p for mod in self.tilts.values() for p in mod.parameters()]

    def y_readout_parameters(self) -> List[nn.Parameter]:
        return list(self.y_readout.parameters())

    def compute_losses(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        future: torch.Tensor,
        unit_innovation_target: torch.Tensor,
        y: Optional[torch.Tensor] = None,
        lambda_act: float = 0.25,
        lambda_tilt: float = 1.0,
        lambda_cov: float = 0.02,
    ) -> Dict[str, torch.Tensor]:
        """Compute strictly separated losses (ZERO context_ids; unit-energy innovation target)."""
        out = self.forward(obs, action)
        target = self.phi(future)
        loss_obs = ((out.base_prediction - target) ** 2).mean()
        # Action-contrastive discrimination on observable streams only
        act_perm = action[torch.roll(torch.arange(obs.shape[0], device=obs.device), shifts=1)]
        base_cf = self._affine_predict(out.latent, act_perm, self.base_intercept, self.base_action_map)
        loss_act = torch.relu(0.15 - ((out.base_prediction - base_cf) ** 2).mean())
        # Unit-energy whitened innovation prediction (IDENTICAL 1.000 target energy across all JEPA arms!)
        loss_innov = ((out.residual_prediction - unit_innovation_target.detach()) ** 2).mean()
        h_c = out.latent - out.latent.mean(dim=0, keepdim=True)
        h_std = torch.sqrt(h_c.var(dim=0, unbiased=False) + 1e-4)
        loss_cov = torch.relu(0.4 - h_std).mean()

        grounded_total = loss_obs + lambda_act * loss_act + lambda_tilt * loss_innov + lambda_cov * loss_cov
        losses: Dict[str, torch.Tensor] = {self.OWNER_GROUNDED: grounded_total}

        if y is not None:
            losses[self.OWNER_Y] = ((out.y_hat - y) ** 2).mean()

        # Active predictive-space tilt head sees base_prediction detached (ZERO grad to shared encoder!)
        base_det = out.base_prediction.detach()
        for tid, mod in self.tilts.items():
            t_pred = mod(obs, action)
            losses[f"tilt:{tid}"] = ((base_det + t_pred - target) ** 2).mean()
        return losses

    def verify_gradient_ownership(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        future: torch.Tensor,
        unit_innovation_target: torch.Tensor,
        y: torch.Tensor,
    ) -> G2OwnershipAudit:
        """Non-updating autograd.grad audit verifying 0.0 cross-owner leakage across ALL 3 paths."""
        all_names = {n for n, _ in self.named_parameters()}
        owners = self.parameter_ownership()
        seen: Dict[str, int] = {}
        for plist in owners.values():
            for n in plist:
                seen[n] = seen.get(n, 0) + 1
        unowned = tuple(sorted(all_names - set(seen.keys())))
        multi = tuple(sorted(n for n, c in seen.items() if c > 1))

        losses = self.compute_losses(obs, action, future, unit_innovation_target=unit_innovation_target, y=y)
        shared = self.shared_grounded_parameters()
        y_params = self.y_readout_parameters()

        g_y_shared = torch.autograd.grad(losses[self.OWNER_Y], shared, retain_graph=True, allow_unused=True)
        max_y_shared = max((float(g.abs().max()) for g in g_y_shared if g is not None), default=0.0)

        max_tilt_shared = 0.0
        max_tilt_y = 0.0
        for tid in self.tilts:
            lt = losses[f"tilt:{tid}"]
            gs = torch.autograd.grad(lt, shared, retain_graph=True, allow_unused=True)
            gy = torch.autograd.grad(lt, y_params, retain_graph=True, allow_unused=True)
            max_tilt_shared = max(max_tilt_shared, max((float(g.abs().max()) for g in gs if g is not None), default=0.0))
            max_tilt_y = max(max_tilt_y, max((float(g.abs().max()) for g in gy if g is not None), default=0.0))

        ok = bool(
            len(self.tilts) >= 1
            and len(unowned) == 0
            and len(multi) == 0
            and max_y_shared == 0.0
            and max_tilt_shared == 0.0
            and max_tilt_y == 0.0
        )
        return G2OwnershipAudit(
            ok=ok,
            max_y_to_shared_grad=max_y_shared,
            max_tilt_to_shared_grad=max_tilt_shared,
            max_tilt_to_y_grad=max_tilt_y,
            active_tilt_count=len(self.tilts),
            unowned_parameters=unowned,
            multiply_owned_parameters=multi,
        )

    def train_step(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        future: torch.Tensor,
        unit_innovation_target: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        lease: Optional[ActiveLease],
        loss_key: str,
        model_tag: str,
        y: Optional[torch.Tensor] = None,
        lambda_act: float = 0.25,
        lambda_tilt: float = 1.0,
        lambda_cov: float = 0.02,
    ) -> float:
        """Execute ONE lease-gated optimizer step (raises GradientAuthorizationError if locked/unapproved)."""
        active = require_active_lease(lease, path_id="G-MIXDOG-02")
        losses = self.compute_losses(
            obs=obs,
            action=action,
            future=future,
            unit_innovation_target=unit_innovation_target,
            y=y,
            lambda_act=lambda_act,
            lambda_tilt=lambda_tilt,
            lambda_cov=lambda_cov,
        )
        if loss_key not in losses:
            raise KeyError(f"loss_key {loss_key!r} not in available losses {sorted(losses.keys())}")
        # Runtime ownership enforcement: optimizer MUST update ONLY parameters owned by loss_key
        owned_names = set(self.parameter_ownership().get(loss_key, []))
        name_by_id = {id(p): n for n, p in self.named_parameters()}
        for group in optimizer.param_groups:
            for p in group["params"]:
                pname = name_by_id.get(id(p))
                if pname is None or pname not in owned_names:
                    raise GradientAuthorizationError(
                        f"gradient ownership violation: optimizer for {loss_key!r} contains non-owned parameter {pname!r}"
                    )
        optimizer.zero_grad(set_to_none=True)
        losses[loss_key].backward()
        active.consume_step(model_tag=model_tag)
        optimizer.step()
        self.model_gradient_steps += 1
        return float(losses[loss_key].detach().item())
