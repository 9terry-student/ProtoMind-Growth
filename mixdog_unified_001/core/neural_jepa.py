"""Gradient-locked neural dual-subspace observable-grounded JEPA with additive operator tilts.

Strict P0 boundary: core/ MUST NEVER import from eval/ or any external world/evaluator module.

Architecture (neural counterpart of core.representation.GroundedDualRepresentation):
  * encoder         h = f_theta(o)
  * base predictor  H_base(o, a) = g(h) + B(h) a   (affine in a, so H_mean(o) = H_base(o, a_mean) exactly)
  * residual head   H_res(o, a) = g_res(h) + B_res(h) a  (predicts innovation target - sg(O(o, a)))
  * grounded target Phi(o_{t+k}) = o_{t+k} P with P a fixed buffer (no EMA target network, no collapse)
  * dual+res bases  action_basis, passive_basis, residual_basis refreshed in closed form under torch.no_grad
                    (exact O(n) covariance solve; zero eigenvector backprop)
  * operator bank   PredictiveOperatorBank: non-gradient observable-only functional operator library
                    with ThreeZonePredictiveGate quarantine; enters encoder ONLY through sg(O)
  * operator tilts  additive predictive-space neural residual heads; each tilt owns only its own parameters
                    and sees base_prediction detached
  * y-readout       linear head on the *detached* code; y-supervision NEVER reaches shared parameters

Every gradient-executing path is behind GRADIENT_EXECUTION_LOCK and a path-scoped authorization context
that automatically restores the lock upon exit.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from .falsification import ThreeZonePredictiveGate
from .types import DecisionZone, GradientAuthorizationError

GRADIENT_EXECUTION_LOCK: bool = True
GRADIENT_AUTHORIZATION_ALLOWLIST: FrozenSet[str] = frozenset()
REGISTERED_APPROVED_PATHS: FrozenSet[str] = frozenset({"G-MIXDOG-01"})
_ACTIVE_STEP_CAP: int = 0
_EXECUTED_GRADIENT_STEPS: int = 0


def is_gradient_locked() -> bool:
    """Live module-level check of GRADIENT_EXECUTION_LOCK (immune to by-value import binding)."""
    return bool(GRADIENT_EXECUTION_LOCK)


def get_executed_gradient_steps() -> int:
    """Return the actual measured count of authorized optimizer.step() calls executed in this process."""
    return int(_EXECUTED_GRADIENT_STEPS)


def record_external_gradient_step(token: Optional[str]) -> None:
    """Verify authorization and count one optimizer step executed by a matched baseline model."""
    global _EXECUTED_GRADIENT_STEPS
    require_gradient_authorization(token)
    _EXECUTED_GRADIENT_STEPS += 1


def require_gradient_authorization(token: Optional[str]) -> None:
    if GRADIENT_EXECUTION_LOCK or token is None or token not in GRADIENT_AUTHORIZATION_ALLOWLIST:
        raise GradientAuthorizationError(
            "gradient execution is locked: backward()/optimizer.step() require GRADIENT_EXECUTION_LOCK=False "
            "AND an allowlisted authorization token"
        )
    if _ACTIVE_STEP_CAP > 0 and _EXECUTED_GRADIENT_STEPS >= _ACTIVE_STEP_CAP:
        raise GradientAuthorizationError(
            f"authorized gradient step cap exceeded: {_EXECUTED_GRADIENT_STEPS} >= {_ACTIVE_STEP_CAP}"
        )


@contextmanager
def authorized_gradient_context(
    path_id: str,
    authorization_token: str,
    max_total_steps: int = 96000,
    prior_executed_steps: int = 0,
) -> Iterator[str]:
    """Unlock gradient execution strictly for a registered approved path and restore lock on exit."""
    global GRADIENT_EXECUTION_LOCK, GRADIENT_AUTHORIZATION_ALLOWLIST, _ACTIVE_STEP_CAP
    if path_id not in REGISTERED_APPROVED_PATHS:
        raise GradientAuthorizationError(f"unregistered or unapproved gradient path: {path_id!r}")
    if not authorization_token or not authorization_token.startswith(f"{path_id}:"):
        raise GradientAuthorizationError(
            f"authorization_token must be prefixed with '{path_id}:' for scoped execution"
        )
    if max_total_steps < 1 or max_total_steps > 96000:
        raise GradientAuthorizationError(f"max_total_steps must be in [1, 96000], got {max_total_steps}")
    if prior_executed_steps < 0:
        raise GradientAuthorizationError(f"prior_executed_steps must be >= 0, got {prior_executed_steps}")
    remaining = int(max_total_steps) - int(prior_executed_steps) - int(_EXECUTED_GRADIENT_STEPS)
    if remaining <= 0:
        raise GradientAuthorizationError(
            f"cumulative authorized step cap already exhausted: prior={prior_executed_steps}, "
            f"in_process={_EXECUTED_GRADIENT_STEPS}, cap={max_total_steps}"
        )
    prev_lock = GRADIENT_EXECUTION_LOCK
    prev_allow = GRADIENT_AUTHORIZATION_ALLOWLIST
    prev_cap = _ACTIVE_STEP_CAP
    GRADIENT_EXECUTION_LOCK = False
    GRADIENT_AUTHORIZATION_ALLOWLIST = frozenset({authorization_token})
    _ACTIVE_STEP_CAP = int(_EXECUTED_GRADIENT_STEPS) + remaining
    try:
        yield authorization_token
    finally:
        GRADIENT_EXECUTION_LOCK = prev_lock
        GRADIENT_AUTHORIZATION_ALLOWLIST = prev_allow
        _ACTIVE_STEP_CAP = prev_cap


@dataclass(frozen=True)
class JEPAOutputs:
    base_prediction: torch.Tensor    # (n, K * phi_dim)
    h_mean: torch.Tensor             # (n, K * phi_dim)
    residual_prediction: torch.Tensor  # (n, K * phi_dim)
    tilt_total: torch.Tensor         # (n, K * phi_dim)
    prediction: torch.Tensor         # (n, K * phi_dim)
    latent: torch.Tensor             # (n, latent_dim)
    action_coords: torch.Tensor      # (n, r_act)
    passive_coords: torch.Tensor     # (n, r_pass)
    residual_coords: torch.Tensor    # (n, r_res)
    y_hat: torch.Tensor              # (n, d_y)


@dataclass(frozen=True)
class PlanInspection:
    ok: bool
    output_shapes: Dict[str, Tuple[int, ...]]
    expected_shapes: Dict[str, Tuple[int, ...]]
    parameter_counts: Dict[str, int]
    total_parameters: int
    ownership: Dict[str, str]
    unowned_parameters: Tuple[str, ...]
    multiply_owned_parameters: Tuple[str, ...]
    gradient_buffers_ok: bool
    no_grad_executed: bool
    issues: Tuple[str, ...]


@dataclass(frozen=True)
class OwnershipAudit:
    ok: bool
    max_y_to_shared_grad: float
    max_tilt_to_shared_grad: float
    max_tilt_to_y_grad: float
    checked_shared_params: int


class PredictiveOperatorBank:
    """Observable-only non-gradient functional operator library in grounded predictive space.

    Fits closed-form nonlinear RFF + linear ridge operators O_k(o, a) -> Phi(o_{t+1..t+K}) purely from
    observable transition streams (never latent variables or downstream y labels). Operators are combined
    via held-out observable predictive performance and guarded by ThreeZonePredictiveGate against poison.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        target_dim: int,
        n_rff: int = 64,
        rff_scale: float = 0.6,
        seed: int = 0,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.target_dim = int(target_dim)
        self.n_rff = int(n_rff)
        rng = np.random.default_rng(int(seed))
        in_dim = self.obs_dim + self.action_dim
        self._omega = rng.normal(0.0, float(rff_scale), size=(in_dim, self.n_rff))
        self._phase = rng.uniform(0.0, 2.0 * np.pi, size=(self.n_rff,))
        self._feature_dim = 1 + in_dim + self.n_rff
        self.operators: Dict[str, np.ndarray] = {}
        self.quarantined: Dict[str, str] = {}
        self.weights: Dict[str, float] = {}
        self._oof_residuals: Dict[str, np.ndarray] = {}
        self._whiten_matrix: np.ndarray = np.eye(self.target_dim, dtype=float)

    def _features(self, obs: np.ndarray, action: np.ndarray) -> np.ndarray:
        oa = np.concatenate([np.asarray(obs, dtype=float), np.asarray(action, dtype=float)], axis=-1)
        rff = np.cos(oa @ self._omega + self._phase) * np.sqrt(2.0 / max(self.n_rff, 1))
        bias = np.ones((oa.shape[0], 1), dtype=float)
        return np.concatenate([bias, oa, rff], axis=-1)

    def fit_and_add_operator(
        self,
        op_id: str,
        obs: np.ndarray,
        action: np.ndarray,
        target_phi: np.ndarray,
        ridge_grid: Sequence[float] = (1e-2, 1e-1, 1.0, 10.0),
    ) -> float:
        """Fit one functional operator in closed form using 2-fold observable CV and store OOF residuals."""
        F = self._features(obs, action)
        Y = np.asarray(target_phi, dtype=float)
        n = F.shape[0]
        half = max(n // 2, 1)
        F1, Y1 = F[:half], Y[:half]
        F2, Y2 = F[half:], Y[half:]
        eye = np.eye(self._feature_dim, dtype=float)
        eye[0, 0] = 0.0
        best_lam = float(ridge_grid[0])
        best_cv = float("inf")
        best_oof = np.zeros_like(Y)
        for lam in ridge_grid:
            W1 = np.linalg.solve(F1.T @ F1 + float(lam) * eye, F1.T @ Y1)
            W2 = np.linalg.solve(F2.T @ F2 + float(lam) * eye, F2.T @ Y2)
            r1 = Y1 - F1 @ W2
            r2 = Y2 - F2 @ W1
            cv = 0.5 * (float(np.mean(r2 ** 2)) + float(np.mean(r1 ** 2)))
            if cv < best_cv:
                best_cv = cv
                best_lam = float(lam)
                best_oof = np.concatenate([r1, r2], axis=0)
        W_full = np.linalg.solve(F.T @ F + best_lam * eye, F.T @ Y)
        self.operators[op_id] = W_full
        self._oof_residuals[op_id] = best_oof
        self.weights[op_id] = 1.0 / max(len(self.operators), 1)
        self._update_prior_whitening()
        return best_cv

    def _update_prior_whitening(self, shrinkage: float = 0.05) -> None:
        """Compute symmetric inverse-sqrt whitening Sigma_prior^{-1/2} strictly from prior-era OOF residuals."""
        active_res = [
            self._oof_residuals[k]
            for k in self.operators
            if k in self._oof_residuals and k not in self.quarantined
        ]
        if not active_res:
            self._whiten_matrix = np.eye(self.target_dim, dtype=float)
            return
        R = np.concatenate(active_res, axis=0)
        Rc = R - R.mean(axis=0, keepdims=True)
        cov = (Rc.T @ Rc) / float(max(Rc.shape[0] - 1, 1))
        cov = 0.5 * (cov + cov.T)
        diag_mean = max(float(np.mean(np.diag(cov))), 1e-6)
        cov_reg = (1.0 - float(shrinkage)) * cov + float(shrinkage) * diag_mean * np.eye(self.target_dim)
        evals, evecs = np.linalg.eigh(cov_reg)
        inv_sqrt = np.maximum(evals, 1e-4 * diag_mean) ** (-0.5)
        W = (evecs * inv_sqrt[None, :]) @ evecs.T
        # Normalize Frobenius scale so mean eigenvalue of W^T W equals 1 (keeps loss scale matched)
        scale = float(np.sqrt(np.mean(inv_sqrt ** 2)))
        self._whiten_matrix = W / max(scale, 1e-8)

    def inject_external_operator(self, op_id: str, weight_matrix: np.ndarray) -> None:
        """Register an externally supplied operator matrix (e.g., for poison or random-content probes)."""
        W = np.asarray(weight_matrix, dtype=float)
        if W.shape != (self._feature_dim, self.target_dim):
            raise ValueError(f"weight_matrix shape {W.shape} != {(self._feature_dim, self.target_dim)}")
        self.operators[op_id] = W.copy()
        self.weights.setdefault(op_id, 0.0)

    def predict_operator(self, op_id: str, obs: np.ndarray, action: np.ndarray) -> np.ndarray:
        return self._features(obs, action) @ self.operators[op_id]

    def calibrate_and_gate(
        self,
        obs_val: np.ndarray,
        action_val: np.ndarray,
        target_val: np.ndarray,
        eps_tol: float = 0.25,
        alpha: float = 0.01,
        temperature: float = 0.2,
    ) -> Dict[str, str]:
        """Screen every operator on held-out observable transitions with ThreeZonePredictiveGate and set BMA weights."""
        Y = np.asarray(target_val, dtype=float)
        null_mse = float(np.mean(Y ** 2))
        n = Y.shape[0]
        half = n // 2
        statuses: Dict[str, str] = {}
        active_scores: Dict[str, float] = {}
        for op_id in sorted(self.operators.keys()):
            pred = self.predict_operator(op_id, obs_val, action_val)
            # Screen whether operator degrades prediction relative to null zero predictor beyond eps_tol * null_mse
            eps_val = float(np.sqrt(max(eps_tol * max(null_mse, 1e-6), 1e-6)))
            gate = ThreeZonePredictiveGate(eps=eps_val, alpha=alpha)
            y_flat = Y.reshape(n, -1)
            p_flat = pred.reshape(n, -1)
            n_chunks = max(min(n // 4, 20), 4)
            chunk_sz = n // n_chunks
            zone = DecisionZone.REFINE
            for c in range(n_chunks):
                sl = slice(c * chunk_sz, (c + 1) * chunk_sz)
                err_op = np.mean((p_flat[sl] - y_flat[sl]) ** 2, axis=1)
                err_null = np.mean(y_flat[sl] ** 2, axis=1)
                excess = np.maximum(err_op - err_null, 0.0)
                rep = gate.update(
                    pred_law_probe=np.sqrt(excess),
                    pred_ref_probe=np.zeros_like(excess),
                    step=c + 1,
                    ref_noise_var=0.0,
                    evidence_id=f"{op_id}:chunk_{c}",
                )
                zone = rep.zone
                if zone == DecisionZone.FALSIFY:
                    break
            mse_op = float(np.mean((pred - Y) ** 2))
            if zone == DecisionZone.FALSIFY or mse_op > null_mse * (1.0 + eps_tol):
                self.quarantined[op_id] = "REJECTED_BY_PREDICTIVE_GATE"
                statuses[op_id] = "QUARANTINED"
            else:
                self.quarantined.pop(op_id, None)
                statuses[op_id] = "ACTIVE"
                # Score by held-out MSE reduction
                active_scores[op_id] = -mse_op / max(temperature * max(null_mse, 1e-6), 1e-6)

        self.weights = {op_id: 0.0 for op_id in self.operators}
        if active_scores:
            m_max = max(active_scores.values())
            exps = {k: float(np.exp(v - m_max)) for k, v in active_scores.items()}
            z = sum(exps.values())
            # Fit optimal non-negative shrinkage scale gamma in [0, 1] on first half, validate on second half
            raw_pred = np.zeros_like(Y)
            for k, ex in exps.items():
                w_k = ex / max(z, 1e-12)
                self.weights[k] = w_k
                raw_pred = raw_pred + w_k * self.predict_operator(k, obs_val, action_val)
            num = float(np.sum(raw_pred[:half] * Y[:half]))
            den = float(np.sum(raw_pred[:half] ** 2)) + 1e-8
            gamma = float(np.clip(num / den, 0.0, 1.0))
            if float(np.mean((gamma * raw_pred[half:] - Y[half:]) ** 2)) > float(np.mean(Y[half:] ** 2)):
                gamma = 0.0
            for k in active_scores:
                self.weights[k] *= gamma
        self._update_prior_whitening()
        return statuses

    def predict(self, obs: np.ndarray, action: np.ndarray) -> np.ndarray:
        F = self._features(obs, action)
        out = np.zeros((F.shape[0], self.target_dim), dtype=float)
        for op_id, w in self.weights.items():
            if w != 0.0 and op_id not in self.quarantined:
                out = out + float(w) * (F @ self.operators[op_id])
        return out

    def predict_torch(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Return strictly detached torch tensor sg(O(obs, action)) with zero autograd history."""
        with torch.no_grad():
            arr = self.predict(obs.detach().cpu().numpy(), action.detach().cpu().numpy())
            return torch.as_tensor(arr, dtype=obs.dtype, device=obs.device).detach()

    def whitened_innovation_torch(
        self, obs: torch.Tensor, action: torch.Tensor, target_phi: torch.Tensor
    ) -> torch.Tensor:
        """Return strictly detached PPWIT innovation Sigma_prior^{-1/2}(target_phi - sg(O(obs, action)))."""
        with torch.no_grad():
            pred = self.predict(obs.detach().cpu().numpy(), action.detach().cpu().numpy())
            res = target_phi.detach().cpu().numpy() - pred
            whitened = res @ self._whiten_matrix
            return torch.as_tensor(whitened, dtype=obs.dtype, device=obs.device).detach()

    def build_matched_random_clone(self, seed: int) -> "PredictiveOperatorBank":
        """Create a knowledge-content control bank with matched operator norms/spectrum but randomized content."""
        rng = np.random.default_rng(int(seed))
        clone = PredictiveOperatorBank(
            self.obs_dim, self.action_dim, self.target_dim, n_rff=self.n_rff, seed=seed + 17
        )
        clone._omega = self._omega.copy()
        clone._phase = self._phase.copy()
        Q_out, _ = np.linalg.qr(rng.normal(size=(self.target_dim, self.target_dim)))
        for op_id, W in self.operators.items():
            # Preserve column norms and Frobenius energy while destroying true input->output mapping
            perm_rows = rng.permutation(self._feature_dim)
            signs = rng.choice([-1.0, 1.0], size=(self._feature_dim, 1))
            clone.operators[op_id] = (W[perm_rows] * signs) @ Q_out
        clone.weights = dict(self.weights)
        clone.quarantined = dict(self.quarantined)
        # Match exact whitening eigenvalue spectrum rotated by random orthogonal Q_out
        clone._whiten_matrix = Q_out.T @ self._whiten_matrix @ Q_out
        return clone


class _OperatorTilt(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, target_dim: int, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim + action_dim, hidden), nn.GELU(), nn.Linear(hidden, target_dim))

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, action], dim=-1))


class GradientLockedNeuralJEPA(nn.Module):
    """Neural dual-subspace observable-grounded JEPA; all gradient execution is locked by default."""

    OWNER_GROUNDED = "grounded_prediction_loss"
    OWNER_Y = "y_readout_loss"
    OWNER_TILT_PREFIX = "operator_tilt_loss:"

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        horizon: int,
        y_dim: int,
        phi_dim: Optional[int] = None,
        hidden_dim: int = 64,
        latent_dim: int = 32,
        action_rank: int = 4,
        passive_rank: int = 4,
        residual_rank: int = 0,
        operator_ids: Tuple[str, ...] = (),
        tilt_hidden: int = 32,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if min(obs_dim, action_dim, horizon, y_dim, hidden_dim, latent_dim) < 1:
            raise ValueError("all dimensions must be >= 1")
        if residual_rank < 0:
            raise ValueError("residual_rank must be >= 0")
        gen = torch.Generator().manual_seed(seed)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.horizon = int(horizon)
        self.y_dim = int(y_dim)
        if phi_dim is None:
            projection = torch.eye(self.obs_dim)
        else:
            projection = torch.randn(self.obs_dim, int(phi_dim), generator=gen) / float(self.obs_dim) ** 0.5
        self.phi_dim = int(projection.shape[1])
        self.target_dim = self.horizon * self.phi_dim
        if action_rank + passive_rank > self.target_dim:
            raise ValueError("action_rank + passive_rank must not exceed horizon * phi_dim")
        if residual_rank > self.target_dim:
            raise ValueError("residual_rank must not exceed horizon * phi_dim")
        self.action_rank = int(action_rank)
        self.passive_rank = int(passive_rank)
        self.residual_rank = int(residual_rank)
        self.model_gradient_steps: int = 0

        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.encoder = nn.Sequential(
                nn.Linear(self.obs_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, latent_dim),
                nn.GELU(),
            )
            self.passive_head = nn.Linear(latent_dim, self.target_dim)
            self.action_head = nn.Linear(latent_dim, self.target_dim * self.action_dim)
            self.residual_passive_head = nn.Linear(latent_dim, self.target_dim)
            self.residual_action_head = nn.Linear(latent_dim, self.target_dim * self.action_dim)
            self.tilts = nn.ModuleDict(
                {
                    op_id: _OperatorTilt(self.obs_dim, self.action_dim, self.target_dim, tilt_hidden)
                    for op_id in operator_ids
                }
            )
            self.y_readout = nn.Linear(self.action_rank + self.passive_rank + self.residual_rank, self.y_dim)
            self.y_readout_innov = (
                nn.Linear(self.residual_rank, self.y_dim) if self.residual_rank > 0 else None
            )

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
        # Observable BIC-BMA mixing weight between tight innovation head and full-dual protective slab head
        self.register_buffer("y_bma_innov_weight", torch.tensor(0.0))

    # ---- forward ---------------------------------------------------------------------------------

    def phi(self, future: torch.Tensor) -> torch.Tensor:
        """Grounded target Phi(o_{t+1..t+K}): (n, K, d_o) -> (n, K * phi_dim); always detached."""
        if future.shape[1:] != (self.horizon, self.obs_dim):
            raise ValueError(f"future must have shape (n, {self.horizon}, {self.obs_dim})")
        return (future.detach() @ self.phi_projection).reshape(future.shape[0], self.target_dim)

    def _predict_from_latent(self, h: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        gain = self.action_head(h).reshape(h.shape[0], self.target_dim, self.action_dim)
        return self.passive_head(h) + torch.einsum("ntd,nd->nt", gain, action)

    def _predict_residual_from_latent(self, h: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        gain = self.residual_action_head(h).reshape(h.shape[0], self.target_dim, self.action_dim)
        return self.residual_passive_head(h) + torch.einsum("ntd,nd->nt", gain, action)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> JEPAOutputs:
        if obs.ndim != 2 or obs.shape[1] != self.obs_dim:
            raise ValueError(f"obs must have shape (n, {self.obs_dim})")
        if action.ndim != 2 or action.shape != (obs.shape[0], self.action_dim):
            raise ValueError(f"action must have shape (n, {self.action_dim})")
        h = self.encoder(obs)
        base = self._predict_from_latent(h, action)
        h_mean = self._predict_from_latent(h, self.action_mean.expand(obs.shape[0], -1))
        res_pred = self._predict_residual_from_latent(h, action)
        # Exact orthogonal decomposition of (base - target_mean) into action_basis (preserving BOTH
        # controllable state s1 and action effect) and passive_basis (orthogonal passive states).
        action_coords = ((base - self.target_mean) @ self.action_basis) / self.action_coord_std
        passive_coords = ((h_mean - self.target_mean) @ self.passive_basis) / self.passive_coord_std
        if self.residual_rank > 0:
            residual_coords = ((res_pred - self.residual_mean) @ self.residual_basis) / self.residual_coord_std
            code = torch.cat([action_coords, passive_coords, residual_coords], dim=-1).detach()
            y_full = self.y_readout(code)
            y_innov = self.y_readout_innov(residual_coords.detach())
            w_in = self.y_bma_innov_weight
            y_hat = (1.0 - w_in) * y_full + w_in * y_innov
        else:
            residual_coords = torch.zeros((obs.shape[0], 0), dtype=obs.dtype, device=obs.device)
            code = torch.cat([action_coords, passive_coords], dim=-1).detach()
            y_hat = self.y_readout(code)
        tilt_total = torch.zeros_like(base)
        for tilt in self.tilts.values():
            tilt_total = tilt_total + tilt(obs, action)
        return JEPAOutputs(
            base_prediction=base,
            h_mean=h_mean,
            residual_prediction=res_pred,
            tilt_total=tilt_total,
            prediction=base + tilt_total,
            latent=h,
            action_coords=action_coords,
            passive_coords=passive_coords,
            residual_coords=residual_coords,
            y_hat=y_hat,
        )

    # ---- non-gradient subspace refresh -------------------------------------------------------------

    @torch.no_grad()
    def refresh_subspaces(self, obs: torch.Tensor, action: torch.Tensor, future: torch.Tensor) -> Dict[str, float]:
        """Exact O(n) closed-form refresh of dual+residual subspace buffers; zero autograd graph."""
        n = obs.shape[0]
        a_mean = action.mean(dim=0)
        self.action_mean.copy_(a_mean)
        target = self.phi(future)
        self.target_mean.copy_(target.mean(dim=0))
        h = self.encoder(obs)
        # Exact identity: (1/n^2) sum_{i,j} B(h_i)(a_j - a_mean)(a_j - a_mean)^T B(h_i)^T = (1/n) sum_i B_i Sigma_a B_i^T
        a_c = action - a_mean
        sigma_a = (a_c.T @ a_c) / float(max(n, 1))
        gains = self.action_head(h).reshape(n, self.target_dim, self.action_dim)
        cov_act = torch.einsum("ntd,de,nse->ts", gains, sigma_a, gains) / float(max(n, 1))
        cov_act = 0.5 * (cov_act + cov_act.T)
        act_evals, act_evecs = torch.linalg.eigh(cov_act)
        act_order = torch.argsort(act_evals, descending=True)
        u_act = act_evecs[:, act_order[: self.action_rank]]

        p_perp = torch.eye(self.target_dim, dtype=target.dtype, device=target.device) - u_act @ u_act.T
        # Compute passive_basis on denoised predictable h_mean orthogonal to action_basis so irreducible
        # background process noise eta_bg does not steal passive eigenvectors from smaller passive sources.
        base_all = self._predict_from_latent(h, action)
        h_mean_all = self._predict_from_latent(h, a_mean.expand(n, -1))
        h_mean_c = (h_mean_all - h_mean_all.mean(dim=0, keepdim=True)) @ p_perp
        cov_pass = (h_mean_c.T @ h_mean_c) / float(max(n - 1, 1))
        cov_pass = 0.5 * (cov_pass + cov_pass.T)
        evals, evecs = torch.linalg.eigh(cov_pass)
        order = torch.argsort(evals, descending=True)
        u_pass = torch.linalg.qr(p_perp @ evecs[:, order[: self.passive_rank]])[0]
        self.action_basis.copy_(u_act)
        self.passive_basis.copy_(u_pass)

        # Calibrate unit-scale coordinate std buffers under no_grad
        act_raw = (base_all - self.target_mean) @ u_act
        pass_raw = (h_mean_all - self.target_mean) @ u_pass
        self.action_coord_std.copy_(act_raw.std(dim=0, unbiased=False).clamp_min(1e-2))
        self.passive_coord_std.copy_(pass_raw.std(dim=0, unbiased=False).clamp_min(1e-2))

        res_pred = self._predict_residual_from_latent(h, action)
        self.residual_mean.copy_(res_pred.mean(dim=0))
        if self.residual_rank > 0:
            r_c = res_pred - self.residual_mean
            cov_res = (r_c.T @ r_c) / float(max(n - 1, 1))
            cov_res = 0.5 * (cov_res + cov_res.T)
            r_evals, r_evecs = torch.linalg.eigh(cov_res)
            r_order = torch.argsort(r_evals, descending=True)
            u_res = r_evecs[:, r_order[: self.residual_rank]]
            self.residual_basis.copy_(u_res)
            res_raw = r_c @ u_res
            self.residual_coord_std.copy_(res_raw.std(dim=0, unbiased=False).clamp_min(1e-2))

        energy = float(act_evals.clamp_min(0).sum())
        return {
            "action_energy_captured": float(act_evals[act_order[: self.action_rank]].clamp_min(0).sum())
            / max(energy, 1e-12),
            "passive_variance_captured": float(evals[order[: self.passive_rank]].clamp_min(0).sum())
            / max(float(evals.clamp_min(0).sum()), 1e-12),
        }

    # ---- gradient ownership --------------------------------------------------------------------

    def owner_parameter_groups(self) -> Dict[str, List[str]]:
        """Explicit mapping from each loss owner to the parameter names it owns (independently audited)."""
        groups: Dict[str, List[str]] = {
            self.OWNER_GROUNDED: [
                f"encoder.{n}" for n, _ in self.encoder.named_parameters()
            ] + [
                f"passive_head.{n}" for n, _ in self.passive_head.named_parameters()
            ] + [
                f"action_head.{n}" for n, _ in self.action_head.named_parameters()
            ] + [
                f"residual_passive_head.{n}" for n, _ in self.residual_passive_head.named_parameters()
            ] + [
                f"residual_action_head.{n}" for n, _ in self.residual_action_head.named_parameters()
            ],
            self.OWNER_Y: [f"y_readout.{n}" for n, _ in self.y_readout.named_parameters()]
            + (
                [f"y_readout_innov.{n}" for n, _ in self.y_readout_innov.named_parameters()]
                if self.y_readout_innov is not None
                else []
            ),
        }
        for op_id, tilt in self.tilts.items():
            groups[self.OWNER_TILT_PREFIX + op_id] = [
                f"tilts.{op_id}.{n}" for n, _ in tilt.named_parameters()
            ]
        return groups

    def gradient_ownership_plan(self) -> Dict[str, str]:
        """Declared owner loss for every trainable parameter (derived from owner_parameter_groups)."""
        plan: Dict[str, str] = {}
        for owner, names in self.owner_parameter_groups().items():
            for name in names:
                plan[name] = owner
        return plan

    def y_readout_parameters(self) -> List[nn.Parameter]:
        params = list(self.y_readout.parameters())
        if self.y_readout_innov is not None:
            params += list(self.y_readout_innov.parameters())
        return params

    @torch.no_grad()
    def calibrate_y_bma_weight(self, obs_few: torch.Tensor, action_few: torch.Tensor, y_few: torch.Tensor) -> float:
        """Compute Schwarz BIC-BMA weight between tight innovation head and full-dual slab head on n_few labels."""
        if self.y_readout_innov is None:
            self.y_bma_innov_weight.fill_(0.0)
            return 0.0
        out = self.forward(obs_few, action_few)
        code = torch.cat([out.action_coords, out.passive_coords, out.residual_coords], dim=-1)
        y_full = self.y_readout(code)
        y_innov = self.y_readout_innov(out.residual_coords)
        n = max(int(y_few.shape[0]), 2)
        mse_full = max(float(((y_full - y_few) ** 2).mean()), 1e-6)
        mse_innov = max(float(((y_innov - y_few) ** 2).mean()), 1e-6)
        p_full = self.action_rank + self.passive_rank + self.residual_rank + 1
        p_innov = self.residual_rank + 1
        bic_full = n * np.log(mse_full) + p_full * np.log(n)
        bic_innov = n * np.log(mse_innov) + p_innov * np.log(n)
        diff = float(np.clip(-0.5 * (bic_innov - bic_full), -20.0, 20.0))
        w_innov = float(1.0 / (1.0 + np.exp(-diff)))
        self.y_bma_innov_weight.fill_(w_innov)
        return w_innov

    def shared_grounded_parameters(self) -> List[nn.Parameter]:
        return (
            list(self.encoder.parameters())
            + list(self.passive_head.parameters())
            + list(self.action_head.parameters())
            + list(self.residual_passive_head.parameters())
            + list(self.residual_action_head.parameters())
        )

    def losses(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        future: torch.Tensor,
        y: Optional[torch.Tensor] = None,
        prior_operator_pred: Optional[torch.Tensor] = None,
        prior_innovation_target: Optional[torch.Tensor] = None,
        context_ids: Optional[torch.Tensor] = None,
        lambda_act: float = 0.2,
        lambda_ctx: float = 0.05,
        lambda_tilt: float = 1.0,
        lambda_cov: float = 0.02,
    ) -> Dict[str, torch.Tensor]:
        out = self.forward(obs, action)
        target = self.phi(future)
        loss_obs = ((out.base_prediction - target) ** 2).mean()

        # Action-contrastive loss: action shift B(h)(a - a_mean) explains target shift above detached h_mean
        act_shift = out.base_prediction - out.h_mean
        loss_act = ((act_shift - (target - out.h_mean.detach())) ** 2).mean()

        # Stopped-gradient operator residual tilt loss:
        #   - If prior_innovation_target is supplied (PPWIT: Sigma_prior^{-1/2}(target - sg(O))), residual_head
        #     predicts the precision-whitened novel-law innovation directly (suppressing high-noise bg channels!).
        #   - Else if prior_operator_pred is supplied, residual_head predicts unweighted target - sg(O).
        #   - Else (Passive-JEPA), O = 0 cleanly with identical weight and capacity.
        if prior_innovation_target is not None:
            loss_op_tilt = ((out.residual_prediction - prior_innovation_target.detach()) ** 2).mean()
        elif prior_operator_pred is not None:
            op_sg = prior_operator_pred.detach()
            loss_op_tilt = ((out.residual_prediction + op_sg - target) ** 2).mean()
        else:
            loss_op_tilt = ((out.residual_prediction - target) ** 2).mean()

        # Context-variance non-collapse (observable context labels only)
        loss_ctx = torch.zeros((), dtype=obs.dtype, device=obs.device)
        if context_ids is not None and out.passive_coords.shape[1] > 0:
            uniq = torch.unique(context_ids)
            ctx_vars = []
            for cid in uniq:
                mask = context_ids == cid
                if int(mask.sum()) >= 4:
                    v = out.passive_coords[mask].var(dim=0, unbiased=False)
                    ctx_vars.append(v)
                    loss_ctx = loss_ctx + torch.relu(0.25 - torch.sqrt(v + 1e-4)).mean()
            if len(ctx_vars) >= 2:
                loss_ctx = loss_ctx / float(len(ctx_vars))

        # VICReg-style variance + off-diagonal covariance regularization on shared latent h
        h_c = out.latent - out.latent.mean(dim=0, keepdim=True)
        h_std = torch.sqrt(h_c.var(dim=0, unbiased=False) + 1e-4)
        var_pen = torch.relu(0.5 - h_std).mean()
        cov_h = (h_c.T @ h_c) / float(max(out.latent.shape[0] - 1, 1))
        off_diag = cov_h - torch.diag(torch.diag(cov_h))
        cov_pen = (off_diag ** 2).mean()
        loss_cov = var_pen + cov_pen

        grounded_total = (
            loss_obs
            + float(lambda_act) * loss_act
            + float(lambda_ctx) * loss_ctx
            + float(lambda_tilt) * loss_op_tilt
            + float(lambda_cov) * loss_cov
        )
        losses: Dict[str, torch.Tensor] = {self.OWNER_GROUNDED: grounded_total}
        if y is not None:
            if self.y_readout_innov is not None:
                code_det = torch.cat(
                    [out.action_coords, out.passive_coords, out.residual_coords], dim=-1
                ).detach()
                loss_y_full = ((self.y_readout(code_det) - y) ** 2).mean()
                loss_y_innov = ((self.y_readout_innov(out.residual_coords.detach()) - y) ** 2).mean()
                losses[self.OWNER_Y] = loss_y_full + loss_y_innov
            else:
                losses[self.OWNER_Y] = ((out.y_hat - y) ** 2).mean()
        base_detached = out.base_prediction.detach()
        tilt_values = {op_id: tilt(obs, action) for op_id, tilt in self.tilts.items()}
        for op_id, value in tilt_values.items():
            others = sum((v.detach() for k, v in tilt_values.items() if k != op_id), torch.zeros_like(value))
            losses[self.OWNER_TILT_PREFIX + op_id] = ((base_detached + others + value - target) ** 2).mean()
        return losses

    def verify_gradient_ownership(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        future: torch.Tensor,
        y: torch.Tensor,
        prior_operator_pred: Optional[torch.Tensor] = None,
    ) -> OwnershipAudit:
        """Verify via torch.autograd.grad (no optimizer step) that y-loss and tilt-loss have 0.0 grad into shared params."""
        losses = self.losses(obs, action, future, y=y, prior_operator_pred=prior_operator_pred)
        shared = self.shared_grounded_parameters()
        y_grads = torch.autograd.grad(losses[self.OWNER_Y], shared, retain_graph=True, allow_unused=True)
        max_y_shared = max((float(g.abs().max()) for g in y_grads if g is not None), default=0.0)

        max_tilt_shared = 0.0
        max_tilt_y = 0.0
        y_params = self.y_readout_parameters()
        for key, loss_val in losses.items():
            if key.startswith(self.OWNER_TILT_PREFIX):
                g_sh = torch.autograd.grad(loss_val, shared, retain_graph=True, allow_unused=True)
                g_y = torch.autograd.grad(loss_val, y_params, retain_graph=True, allow_unused=True)
                max_tilt_shared = max(max_tilt_shared, max((float(g.abs().max()) for g in g_sh if g is not None), default=0.0))
                max_tilt_y = max(max_tilt_y, max((float(g.abs().max()) for g in g_y if g is not None), default=0.0))
        ok = (max_y_shared == 0.0) and (max_tilt_shared == 0.0) and (max_tilt_y == 0.0)
        return OwnershipAudit(
            ok=ok,
            max_y_to_shared_grad=max_y_shared,
            max_tilt_to_shared_grad=max_tilt_shared,
            max_tilt_to_y_grad=max_tilt_y,
            checked_shared_params=len(shared),
        )

    # ---- locked gradient paths -----------------------------------------------------------------

    def backward_losses(self, losses: Mapping[str, torch.Tensor], authorization_token: Optional[str]) -> None:
        require_gradient_authorization(authorization_token)
        total = torch.stack([v for v in losses.values()]).sum()
        total.backward()

    def optimizer_step(
        self,
        optimizer: torch.optim.Optimizer,
        authorization_token: Optional[str],
        max_model_steps: int = 2000,
    ) -> None:
        global _EXECUTED_GRADIENT_STEPS
        require_gradient_authorization(authorization_token)
        if self.model_gradient_steps >= int(max_model_steps):
            raise GradientAuthorizationError(
                f"per-model step cap exceeded: {self.model_gradient_steps} >= {max_model_steps}"
            )
        optimizer.step()
        self.model_gradient_steps += 1
        _EXECUTED_GRADIENT_STEPS += 1

    def train_step(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        future: torch.Tensor,
        y: Optional[torch.Tensor],
        optimizer: torch.optim.Optimizer,
        authorization_token: Optional[str],
        prior_operator_pred: Optional[torch.Tensor] = None,
        prior_innovation_target: Optional[torch.Tensor] = None,
        context_ids: Optional[torch.Tensor] = None,
        loss_keys: Optional[Sequence[str]] = None,
        lambda_act: float = 0.2,
        lambda_ctx: float = 0.05,
        lambda_tilt: float = 1.0,
        lambda_cov: float = 0.02,
        max_model_steps: int = 2000,
    ) -> Dict[str, float]:
        require_gradient_authorization(authorization_token)
        optimizer.zero_grad(set_to_none=True)
        all_losses = self.losses(
            obs,
            action,
            future,
            y=y,
            prior_operator_pred=prior_operator_pred,
            prior_innovation_target=prior_innovation_target,
            context_ids=context_ids,
            lambda_act=lambda_act,
            lambda_ctx=lambda_ctx,
            lambda_tilt=lambda_tilt,
            lambda_cov=lambda_cov,
        )
        selected = (
            {k: all_losses[k] for k in loss_keys if k in all_losses}
            if loss_keys is not None
            else all_losses
        )
        self.backward_losses(selected, authorization_token)
        self.optimizer_step(optimizer, authorization_token, max_model_steps=max_model_steps)
        return {k: float(v.detach()) for k, v in selected.items()}

    # ---- non-gradient inspection ---------------------------------------------------------------

    def inspect_plan_no_grad(self, batch_size: int = 4) -> PlanInspection:
        """Verify forward shapes, parameter counts and gradient ownership without any backward pass."""
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        grads_before = {n: p.grad is None for n, p in self.named_parameters()}
        issues: List[str] = []
        with torch.no_grad():
            dtype = self.phi_projection.dtype
            obs = torch.zeros(batch_size, self.obs_dim, dtype=dtype)
            action = torch.zeros(batch_size, self.action_dim, dtype=dtype)
            future = torch.zeros(batch_size, self.horizon, self.obs_dim, dtype=dtype)
            out = self.forward(obs, action)
            target = self.phi(future)
            outputs = {
                "base_prediction": out.base_prediction,
                "h_mean": out.h_mean,
                "residual_prediction": out.residual_prediction,
                "tilt_total": out.tilt_total,
                "prediction": out.prediction,
                "action_coords": out.action_coords,
                "passive_coords": out.passive_coords,
                "residual_coords": out.residual_coords,
                "y_hat": out.y_hat,
                "grounded_target": target,
            }
            if any(t.requires_grad for t in outputs.values()):
                issues.append("forward under no_grad produced a tensor requiring grad")
        expected = {
            "base_prediction": (batch_size, self.target_dim),
            "h_mean": (batch_size, self.target_dim),
            "residual_prediction": (batch_size, self.target_dim),
            "tilt_total": (batch_size, self.target_dim),
            "prediction": (batch_size, self.target_dim),
            "action_coords": (batch_size, self.action_rank),
            "passive_coords": (batch_size, self.passive_rank),
            "residual_coords": (batch_size, self.residual_rank),
            "y_hat": (batch_size, self.y_dim),
            "grounded_target": (batch_size, self.target_dim),
        }
        shapes = {k: tuple(v.shape) for k, v in outputs.items()}
        for key, shape in expected.items():
            if shapes[key] != shape:
                issues.append(f"{key}: shape {shapes[key]} != expected {shape}")

        groups = self.owner_parameter_groups()
        owner_hits: Dict[str, List[str]] = {}
        for owner, names in groups.items():
            for name in names:
                owner_hits.setdefault(name, []).append(owner)
        plan = {n: owners[0] for n, owners in owner_hits.items() if len(owners) == 1}
        param_names = [n for n, _ in self.named_parameters()]
        counts: Dict[str, int] = {}
        for name, p in self.named_parameters():
            owner = plan.get(name, "")
            counts[owner] = counts.get(owner, 0) + p.numel()
        unowned = tuple(n for n in param_names if n not in owner_hits)
        multiply = tuple(n for n, owners in owner_hits.items() if len(owners) > 1)
        if unowned:
            issues.append(f"unowned parameters: {unowned}")
        if multiply:
            issues.append(f"multiply-owned parameters: {multiply}")
        if plan.get("y_readout.weight") != self.OWNER_Y or plan.get("y_readout.bias") != self.OWNER_Y:
            issues.append("y-readout parameters are not isolated to the y-readout loss")
        expected_readout_in = self.action_rank + self.passive_rank + self.residual_rank
        if self.y_readout.in_features != expected_readout_in:
            issues.append("y-readout does not consume exactly the dual+residual code")

        buffers_ok = all(not b.requires_grad for b in self.buffers())
        buffer_names = {n for n, _ in self.named_buffers()}
        for required in (
            "phi_projection",
            "action_basis",
            "passive_basis",
            "residual_basis",
            "action_mean",
            "target_mean",
            "residual_mean",
        ):
            if required not in buffer_names:
                buffers_ok = False
        if not buffers_ok:
            issues.append("subspace/target buffers must exist and be non-differentiable")
        no_grad_executed = all(
            p.grad is None for n, p in self.named_parameters() if grads_before.get(n, True)
        )
        if not no_grad_executed:
            issues.append("parameter gradients appeared during inspection")
        return PlanInspection(
            ok=not issues,
            output_shapes=shapes,
            expected_shapes=expected,
            parameter_counts=counts,
            total_parameters=sum(counts.values()),
            ownership=plan,
            unowned_parameters=unowned,
            multiply_owned_parameters=multiply,
            gradient_buffers_ok=buffers_ok,
            no_grad_executed=no_grad_executed,
            issues=tuple(issues),
        )

