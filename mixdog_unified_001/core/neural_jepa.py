"""Gradient-locked neural dual-subspace observable-grounded JEPA with additive operator tilts.

Strict P0 boundary: core/ MUST NEVER import from eval/ or any external world/evaluator module.

Architecture (neural counterpart of core.representation.GroundedDualRepresentation):
  * encoder        h = f_theta(o)
  * predictor      H(o, a) = g(h) + B(h) a   (affine in a, so H_mean(o) = H(o, a_mean) exactly)
  * grounded target Phi(o_{t+k}) = o_{t+k} P with P a fixed buffer (no EMA target network, no collapse)
  * dual subspaces action_basis = col(H_{do(a)} - H_mean), passive_basis = orthogonal residual principal
    directions; both are buffers refreshed in closed form under torch.no_grad (zero eigenvector backprop)
  * operator tilts additive predictive-space residual heads; each tilt owns only its own parameters and
    sees the base prediction detached, so it cannot overwrite other-source information
  * y-readout       linear head on the *detached* dual code; y-supervision never reaches shared params

Every gradient-executing path is behind GRADIENT_EXECUTION_LOCK and an authorization allowlist.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Mapping, Optional, Tuple

import torch
from torch import nn

from .types import GradientAuthorizationError

GRADIENT_EXECUTION_LOCK: bool = True
GRADIENT_AUTHORIZATION_ALLOWLIST: FrozenSet[str] = frozenset()
_EXECUTED_GRADIENT_STEPS: int = 0


def get_executed_gradient_steps() -> int:
    """Return the actual measured count of authorized optimizer.step() calls executed in this process."""
    return int(_EXECUTED_GRADIENT_STEPS)


def require_gradient_authorization(token: Optional[str]) -> None:
    if GRADIENT_EXECUTION_LOCK or token is None or token not in GRADIENT_AUTHORIZATION_ALLOWLIST:
        raise GradientAuthorizationError(
            "gradient execution is locked: backward()/optimizer.step() require GRADIENT_EXECUTION_LOCK=False "
            "AND an allowlisted authorization token"
        )


@dataclass(frozen=True)
class JEPAOutputs:
    base_prediction: torch.Tensor    # (n, K * phi_dim)
    h_mean: torch.Tensor             # (n, K * phi_dim)
    tilt_total: torch.Tensor         # (n, K * phi_dim)
    prediction: torch.Tensor         # (n, K * phi_dim)
    action_coords: torch.Tensor      # (n, r_act)
    passive_coords: torch.Tensor     # (n, r_pass)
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
        operator_ids: Tuple[str, ...] = (),
        tilt_hidden: int = 32,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if min(obs_dim, action_dim, horizon, y_dim, hidden_dim, latent_dim) < 1:
            raise ValueError("all dimensions must be >= 1")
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
        self.action_rank = int(action_rank)
        self.passive_rank = int(passive_rank)

        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.encoder = nn.Sequential(
                nn.Linear(self.obs_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, latent_dim), nn.GELU()
            )
            self.passive_head = nn.Linear(latent_dim, self.target_dim)
            self.action_head = nn.Linear(latent_dim, self.target_dim * self.action_dim)
            self.tilts = nn.ModuleDict(
                {
                    op_id: _OperatorTilt(self.obs_dim, self.action_dim, self.target_dim, tilt_hidden)
                    for op_id in operator_ids
                }
            )
            self.y_readout = nn.Linear(self.action_rank + self.passive_rank, self.y_dim)

        basis = torch.linalg.qr(torch.randn(self.target_dim, self.target_dim, generator=gen))[0]
        self.register_buffer("phi_projection", projection)
        self.register_buffer("action_mean", torch.zeros(self.action_dim))
        self.register_buffer("target_mean", torch.zeros(self.target_dim))
        self.register_buffer("action_basis", basis[:, : self.action_rank].clone())
        self.register_buffer("passive_basis", basis[:, self.action_rank : self.action_rank + self.passive_rank].clone())

    # ---- forward ---------------------------------------------------------------------------------

    def phi(self, future: torch.Tensor) -> torch.Tensor:
        """Grounded target Phi(o_{t+1..t+K}): (n, K, d_o) -> (n, K * phi_dim); always detached."""
        if future.shape[1:] != (self.horizon, self.obs_dim):
            raise ValueError(f"future must have shape (n, {self.horizon}, {self.obs_dim})")
        return (future.detach() @ self.phi_projection).reshape(future.shape[0], self.target_dim)

    def _predict_from_latent(self, h: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        gain = self.action_head(h).reshape(h.shape[0], self.target_dim, self.action_dim)
        return self.passive_head(h) + torch.einsum("ntd,nd->nt", gain, action)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> JEPAOutputs:
        if obs.ndim != 2 or obs.shape[1] != self.obs_dim:
            raise ValueError(f"obs must have shape (n, {self.obs_dim})")
        if action.ndim != 2 or action.shape != (obs.shape[0], self.action_dim):
            raise ValueError(f"action must have shape (n, {self.action_dim})")
        h = self.encoder(obs)
        base = self._predict_from_latent(h, action)
        h_mean = self._predict_from_latent(h, self.action_mean.expand(obs.shape[0], -1))
        action_coords = (base - h_mean) @ self.action_basis
        passive_coords = (h_mean - self.target_mean) @ self.passive_basis
        tilt_total = torch.zeros_like(base)
        for tilt in self.tilts.values():
            tilt_total = tilt_total + tilt(obs, action)
        code = torch.cat([action_coords, passive_coords], dim=-1).detach()
        return JEPAOutputs(
            base_prediction=base,
            h_mean=h_mean,
            tilt_total=tilt_total,
            prediction=base + tilt_total,
            action_coords=action_coords,
            passive_coords=passive_coords,
            y_hat=self.y_readout(code),
        )

    # ---- non-gradient subspace refresh -------------------------------------------------------------

    @torch.no_grad()
    def refresh_subspaces(self, obs: torch.Tensor, action: torch.Tensor, future: torch.Tensor) -> Dict[str, float]:
        """Closed-form refresh of the dual-subspace buffers; no autograd graph is ever built."""
        n = obs.shape[0]
        self.action_mean.copy_(action.mean(dim=0))
        target = self.phi(future)
        self.target_mean.copy_(target.mean(dim=0))
        h = self.encoder(obs)
        h_mean = self._predict_from_latent(h, self.action_mean.expand(n, -1))
        diffs = torch.cat(
            [self._predict_from_latent(h, action[j].expand(n, -1)) - h_mean for j in range(n)], dim=0
        )
        _, svals, vh = torch.linalg.svd(diffs, full_matrices=False)
        u_act = vh[: self.action_rank].T
        p_perp = torch.eye(self.target_dim, dtype=target.dtype) - u_act @ u_act.T
        z = (target - self.target_mean) @ p_perp
        evals, evecs = torch.linalg.eigh(z.T @ z / max(n - 1, 1))
        order = torch.argsort(evals, descending=True)
        u_pass = torch.linalg.qr(p_perp @ evecs[:, order[: self.passive_rank]])[0]
        self.action_basis.copy_(u_act)
        self.passive_basis.copy_(u_pass)
        energy = float((svals ** 2).sum())
        return {
            "action_energy_captured": float((svals[: self.action_rank] ** 2).sum()) / energy if energy > 0 else 0.0,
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
            ],
            self.OWNER_Y: [f"y_readout.{n}" for n, _ in self.y_readout.named_parameters()],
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

    def losses(self, obs: torch.Tensor, action: torch.Tensor, future: torch.Tensor, y: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.forward(obs, action)
        target = self.phi(future)
        losses: Dict[str, torch.Tensor] = {
            self.OWNER_GROUNDED: ((out.base_prediction - target) ** 2).mean(),
            self.OWNER_Y: ((out.y_hat - y) ** 2).mean(),
        }
        base_detached = out.base_prediction.detach()
        tilt_values = {op_id: tilt(obs, action) for op_id, tilt in self.tilts.items()}
        for op_id, value in tilt_values.items():
            others = sum((v.detach() for k, v in tilt_values.items() if k != op_id), torch.zeros_like(value))
            losses[self.OWNER_TILT_PREFIX + op_id] = ((base_detached + others + value - target) ** 2).mean()
        return losses

    # ---- locked gradient paths -----------------------------------------------------------------

    def backward_losses(self, losses: Mapping[str, torch.Tensor], authorization_token: Optional[str]) -> None:
        require_gradient_authorization(authorization_token)
        total = torch.stack([v for v in losses.values()]).sum()
        total.backward()

    def optimizer_step(self, optimizer: torch.optim.Optimizer, authorization_token: Optional[str]) -> None:
        global _EXECUTED_GRADIENT_STEPS
        require_gradient_authorization(authorization_token)
        optimizer.step()
        _EXECUTED_GRADIENT_STEPS += 1

    def train_step(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        future: torch.Tensor,
        y: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        authorization_token: Optional[str],
    ) -> Dict[str, float]:
        require_gradient_authorization(authorization_token)
        optimizer.zero_grad(set_to_none=True)
        losses = self.losses(obs, action, future, y)
        self.backward_losses(losses, authorization_token)
        self.optimizer_step(optimizer, authorization_token)
        return {k: float(v.detach()) for k, v in losses.items()}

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
                "tilt_total": out.tilt_total,
                "prediction": out.prediction,
                "action_coords": out.action_coords,
                "passive_coords": out.passive_coords,
                "y_hat": out.y_hat,
                "grounded_target": target,
            }
            if any(t.requires_grad for t in outputs.values()):
                issues.append("forward under no_grad produced a tensor requiring grad")
        expected = {
            "base_prediction": (batch_size, self.target_dim),
            "h_mean": (batch_size, self.target_dim),
            "tilt_total": (batch_size, self.target_dim),
            "prediction": (batch_size, self.target_dim),
            "action_coords": (batch_size, self.action_rank),
            "passive_coords": (batch_size, self.passive_rank),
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
        expected_readout_in = self.action_rank + self.passive_rank
        if self.y_readout.in_features != expected_readout_in:
            issues.append("y-readout does not consume exactly the dual code")

        buffers_ok = all(not b.requires_grad for b in self.buffers())
        buffer_names = {n for n, _ in self.named_buffers()}
        for required in ("phi_projection", "action_basis", "passive_basis", "action_mean", "target_mean"):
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
