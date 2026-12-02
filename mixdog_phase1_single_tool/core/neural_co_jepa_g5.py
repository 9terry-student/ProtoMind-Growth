"""Phase 1B Neural DEH-CO-JEPA (G-MIXDOG-05) — LOCKED / ZERO STEPS EXECUTED.

Implements the canonical Dual-Excitation Hinge CO-JEPA (DEH-CO-JEPA) architecture
and objective derived and audited in docs/06_NEURAL_CO_JEPA_MATHEMATICAL_THEORY_KO.md:
- Residual linear skip + smooth 2-layer SiLU encoder E_theta(x) -> R (no z_std division).
- Orientation-preserving Aff+(1) operators T_a(z) = (softplus(alpha_a) + a_min) * z + b_a.
- 1/2/3-step composition prediction residuals E_act + w2*E_comp2 + w3*E_comp3.
- Dual-Excitation Squared Hinges on exact ridge-regularized Danskin envelope E_null
  and action-conditional state-blind variance E_no_state (eliminates M1 constant collapse
  and M2 multiplicative eta-leakage trap).
- Affine-invariant upper kurtosis cap hinge (kappa_max = 6.5, eps_var = 1e-6).

AUTHORITY LOCK:
- G-MIXDOG-05 is NOT approved for execution.
- Any attempt to invoke training or optimizer steps raises PermissionError.
- Core NEVER imports eval/ or any legacy ProtoMind/UFR module.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mixdog_phase1_single_tool.core.types import AffineOperator, EpisodeBatch


GRADIENT_LOCK_G_MIXDOG_05: bool = True
EXECUTED_GRADIENT_STEPS_G_MIXDOG_05: int = 0
MAX_TOTAL_STEPS_CAP_G_MIXDOG_05: int = 320_000
LEARNER_FIXED_SEED_G5: int = 1100501


@dataclass(frozen=True)
class NeuralCOJEPAConfig:
    obs_dim: int
    n_actions: int
    hidden_dim: int = 32
    mu_hinge: float = 4.0
    w_comp2: float = 0.5
    w_comp3: float = 0.25
    eps_hinge: float = 1e-6
    eps_var: float = 1e-6
    ridge_null: float = 1e-8
    kurt_max: float = 6.5
    lam_kurt: float = 0.05
    lam_mean: float = 0.01
    a_min: float = 0.05
    # Optimization & selection hyperparameters (inactive while GRADIENT_LOCK_G_MIXDOG_05=True)
    lr: float = 3e-3
    weight_decay: float = 1e-4
    grad_clip_norm: float = 5.0
    n_steps: int = 350
    n_starts: int = 2
    learner_seed: int = LEARNER_FIXED_SEED_G5
    # Scale- and translation-invariant observable certification thresholds on D_cert:
    # - frac_action_var = E_null / Var(z_1) >= 0.08 blocks C7 z = kappa*(nu2 + eps*u) for any kappa/mean
    # - frac_state_var = E_no_state / Var(z_1) >= 0.25 blocks echo-dominated z = kappa*(e_t + eps*u)
    # - r_comp3_null = E_comp3 / E_null_3 <= 0.25 enforces 3-step accuracy over 3-step action-blind baseline
    cert_max_r_null: float = 0.30
    cert_max_r_no_state: float = 0.30
    cert_max_r_comp3_null: float = 0.25
    cert_min_frac_action_var: float = 0.08
    cert_min_frac_state_var: float = 0.25
    cert_min_r2_1step: float = 0.70
    cert_min_r2_comp3: float = 0.50
    cert_max_kurt: float = 8.0


@dataclass(frozen=True)
class NeuralFitDiagnostics:
    status: str  # APPROVED, ABSTAIN, UNAVAILABLE
    reason: str
    executed_steps: int
    selected_start: int
    select_deh_loss: float
    cert_r_null: float
    cert_r_no_state: float
    cert_r_comp3_null: float
    cert_frac_action_var: float
    cert_frac_state_var: float
    cert_deh_loss: float
    cert_r2_1step: float
    cert_r2_comp3: float
    cert_kurt_z: float


def _init_linear_deterministic(layer: nn.Linear, gen: torch.Generator, gain: float = 1.0) -> None:
    fan_in = layer.weight.shape[1]
    bound = gain / math.sqrt(max(1, fan_in))
    with torch.no_grad():
        w = torch.empty_like(layer.weight).uniform_(-bound, bound, generator=gen)
        layer.weight.copy_(w)
        if layer.bias is not None:
            layer.bias.zero_()


class ResidualSiLUEncoder(nn.Module):
    """Residual linear-skip + smooth 2-layer SiLU scalar encoder E_theta(x) -> R."""

    def __init__(self, obs_dim: int, hidden_dim: int = 32, init_seed: int = LEARNER_FIXED_SEED_G5) -> None:
        super().__init__()
        self.linear_skip = nn.Linear(obs_dim, 1)
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, 1)
        self.reset_parameters_deterministic(init_seed)

    def reset_parameters_deterministic(self, seed: int) -> None:
        gen = torch.Generator().manual_seed(int(seed))
        _init_linear_deterministic(self.linear_skip, gen, gain=1.0)
        _init_linear_deterministic(self.fc1, gen, gain=1.0)
        _init_linear_deterministic(self.fc2, gen, gain=1.0)
        _init_linear_deterministic(self.fc_out, gen, gain=0.25)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(x))
        h = F.silu(self.fc2(h))
        return (self.linear_skip(x) + self.fc_out(h)).squeeze(-1)


def compute_deh_loss_from_latent(
    z_ep: torch.Tensor,
    actions_ep: torch.Tensor,
    slopes: torch.Tensor,
    intercepts: torch.Tensor,
    cfg: NeuralCOJEPAConfig,
) -> Dict[str, torch.Tensor]:
    """Exact Definition N0 DEH-CO-JEPA loss on episode latent trajectories z_ep (N_ep, H+1).

    Uses exact ridge-regularized Danskin envelope for E_null and exact Danskin envelope
    for E_no_state so detached optimal coefficients yield zero envelope gradient bias.
    """
    if z_ep.ndim != 2 or actions_ep.ndim != 2:
        raise ValueError(f"Expected z_ep (N, H+1) and actions_ep (N, H), got {z_ep.shape}, {actions_ep.shape}")
    n_ep, t_len = z_ep.shape
    horizon = actions_ep.shape[1]
    if t_len != horizon + 1 or n_ep != actions_ep.shape[0] or horizon < 1:
        raise ValueError(f"Incompatible shapes: z_ep={z_ep.shape}, actions_ep={actions_ep.shape}")

    def _apply(z_in: torch.Tensor, act_in: torch.Tensor) -> torch.Tensor:
        return slopes[act_in] * z_in + intercepts[act_in]

    # 1-step prediction residual E_act
    z0_1 = z_ep[:, :-1]
    z1_1 = z_ep[:, 1:]
    p1 = _apply(z0_1, actions_ep)
    e_act = torch.mean((z1_1 - p1) ** 2)

    # 2-step composition residual E_comp2
    zero = z_ep.new_zeros(())
    if horizon >= 2 and cfg.w_comp2 > 0.0:
        p2 = _apply(p1[:, :-1], actions_ep[:, 1:])
        e_comp2 = torch.mean((z_ep[:, 2:] - p2) ** 2)
    else:
        e_comp2 = zero

    # 3-step composition residual E_comp3
    if horizon >= 3 and cfg.w_comp3 > 0.0:
        p3 = _apply(_apply(p1[:, :-2], actions_ep[:, 1:-1]), actions_ep[:, 2:])
        e_comp3 = torch.mean((z_ep[:, 3:] - p3) ** 2)
    else:
        e_comp3 = zero

    e_comp = cfg.w_comp2 * e_comp2 + cfg.w_comp3 * e_comp3

    # Exact ridge-regularized Danskin envelope E_null_tilde(z):
    # min_alpha { E[(z1_c - alpha * z0_c)^2] + ridge_null * alpha^2 }
    # Exact stationary minimizer alpha* = Cov(z0, z1) / (Var(z0) + ridge_null) -> d/d(alpha) == 0 identically.
    z0_f = z0_1.reshape(-1)
    z1_f = z1_1.reshape(-1)
    a0_f = actions_ep.reshape(-1)
    z0_c = z0_f - torch.mean(z0_f)
    z1_c = z1_f - torch.mean(z1_f)
    alpha_star = (torch.mean(z0_c * z1_c) / (torch.mean(z0_c ** 2) + cfg.ridge_null)).detach()
    e_null = torch.mean((z1_c - alpha_star * z0_c) ** 2) + cfg.ridge_null * (alpha_star ** 2)

    # Exact Danskin envelope E_no_state(z) = E_a[Var(z_{t+1} | a)]
    e_nost_sum = zero
    for a in range(cfg.n_actions):
        mask = a0_f == a
        if torch.any(mask):
            za = z1_f[mask]
            ca = torch.mean(za).detach()
            e_nost_sum = e_nost_sum + torch.sum((za - ca) ** 2)
    e_no_state = e_nost_sum / float(z1_f.numel())

    # Dual-Excitation Squared Hinges
    h_null = F.relu(1.0 - torch.sqrt(e_null + cfg.eps_hinge)) ** 2
    h_no_state = F.relu(1.0 - torch.sqrt(e_no_state + cfg.eps_hinge)) ** 2
    loss_hinge = cfg.mu_hinge * (h_null + h_no_state)

    # Affine-invariant upper kurtosis cap hinge
    z_flat = z_ep.reshape(-1)
    z_mean = torch.mean(z_flat)
    z_centered = z_flat - z_mean
    var_z = torch.mean(z_centered ** 2)
    m4_z = torch.mean(z_centered ** 4)
    kurt_z = m4_z / ((var_z + cfg.eps_var) ** 2)
    loss_kurt = cfg.lam_kurt * (F.relu(kurt_z - cfg.kurt_max) ** 2)

    # Translation gauge anchor
    loss_mean = cfg.lam_mean * (z_mean ** 2)

    loss = e_act + e_comp + loss_hinge + loss_kurt + loss_mean
    return {
        "loss": loss,
        "e_act": e_act,
        "e_comp": e_comp,
        "e_comp2": e_comp2,
        "e_comp3": e_comp3,
        "e_null": e_null,
        "e_no_state": e_no_state,
        "h_null": h_null,
        "h_no_state": h_no_state,
        "loss_hinge": loss_hinge,
        "kurt_z": kurt_z,
        "loss_kurt": loss_kurt,
        "loss_mean": loss_mean,
        "var_z": var_z,
    }


def _split_episodes_60_20_20(batch: EpisodeBatch) -> Tuple[EpisodeBatch, EpisodeBatch, EpisodeBatch]:
    """Deterministic contiguous episode-level 60/20/20 split (exact 108/36/36 at N_ep=180)."""
    n = batch.n_episodes
    n_tr = int(round(0.6 * n))
    n_sel = int(round(0.2 * n))
    return (
        EpisodeBatch(obs=batch.obs[:n_tr], actions=batch.actions[:n_tr], n_actions=batch.n_actions),
        EpisodeBatch(
            obs=batch.obs[n_tr : n_tr + n_sel],
            actions=batch.actions[n_tr : n_tr + n_sel],
            n_actions=batch.n_actions,
        ),
        EpisodeBatch(
            obs=batch.obs[n_tr + n_sel :],
            actions=batch.actions[n_tr + n_sel :],
            n_actions=batch.n_actions,
        ),
    )


def _record_executed_steps(n_steps: int) -> None:
    global EXECUTED_GRADIENT_STEPS_G_MIXDOG_05
    req = int(n_steps)
    if EXECUTED_GRADIENT_STEPS_G_MIXDOG_05 + req > MAX_TOTAL_STEPS_CAP_G_MIXDOG_05:
        raise RuntimeError(
            f"G-MIXDOG-05 runtime step cap exceeded: executed={EXECUTED_GRADIENT_STEPS_G_MIXDOG_05}, "
            f"requested={req}, cap={MAX_TOTAL_STEPS_CAP_G_MIXDOG_05}"
        )
    EXECUTED_GRADIENT_STEPS_G_MIXDOG_05 += req


class StepBudgetTracker:
    """Hard step-budget guard ensuring total executed optimizer steps never exceed total_steps_cap."""

    def __init__(self, total_steps_cap: int) -> None:
        if total_steps_cap < 0:
            raise ValueError("total_steps_cap must be >= 0")
        self.total_steps_cap = int(total_steps_cap)
        self.allocated_steps = 0

    @property
    def remaining(self) -> int:
        return self.total_steps_cap - self.allocated_steps

    def reserve(self, requested_steps: int) -> int:
        req = int(requested_steps)
        if req < 0:
            raise ValueError("requested_steps must be >= 0")
        if self.allocated_steps + req > self.total_steps_cap:
            raise RuntimeError(
                f"G-MIXDOG-05 step budget exceeded: allocated={self.allocated_steps}, "
                f"requested={req}, cap={self.total_steps_cap}"
            )
        self.allocated_steps += req
        return req


class NeuralCOJEPAG5(nn.Module):
    """Differentiable Neural DEH-CO-JEPA encoder + orientation-preserving Aff+(1) operators."""

    def __init__(self, cfg: NeuralCOJEPAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = ResidualSiLUEncoder(
            obs_dim=cfg.obs_dim,
            hidden_dim=cfg.hidden_dim,
            init_seed=cfg.learner_seed,
        )
        # Positive slopes via softplus + a_min (initialized to exact identity slope = 1.0)
        init_raw = math.log(math.expm1(max(1e-6, 1.0 - cfg.a_min)))
        self.raw_slopes = nn.Parameter(torch.full((cfg.n_actions,), init_raw, dtype=torch.float32))
        self.intercepts = nn.Parameter(torch.zeros(cfg.n_actions, dtype=torch.float32))
        self.fitted_: bool = False
        self.diagnostics_: Optional[NeuralFitDiagnostics] = None
        self.start_histories_: List[Dict[str, Any]] = []

    def reset_parameters_deterministic(self, seed: int) -> None:
        self.encoder.reset_parameters_deterministic(seed)
        init_raw = math.log(math.expm1(max(1e-6, 1.0 - self.cfg.a_min)))
        with torch.no_grad():
            self.raw_slopes.fill_(init_raw)
            self.intercepts.zero_()

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def _require_fitted(self) -> None:
        if not self.fitted_:
            raise RuntimeError("NeuralCOJEPAG5 is not fitted (or last fit returned UNAVAILABLE).")

    def encode_numpy(self, x: np.ndarray) -> np.ndarray:
        self._require_fitted()
        with torch.no_grad():
            xt = torch.as_tensor(x, dtype=self.raw_slopes.dtype)
            return self.encode(xt).detach().cpu().numpy().astype(np.float64)

    def slopes(self) -> torch.Tensor:
        return F.softplus(self.raw_slopes) + self.cfg.a_min

    def apply_operator(self, z: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.slopes()[actions] * z + self.intercepts[actions]

    def get_affine_operators(self) -> Dict[int, AffineOperator]:
        self._require_fitted()
        with torch.no_grad():
            sl = self.slopes().detach().cpu().numpy()
            ic = self.intercepts.detach().cpu().numpy()
        return {a: AffineOperator(a=float(sl[a]), b=float(ic[a])) for a in range(self.cfg.n_actions)}

    def rollout_latent_numpy(self, x0: np.ndarray, action_seq: np.ndarray) -> np.ndarray:
        """Pure inference k-step latent rollout using learned Aff+(1) operators."""
        self._require_fitted()
        z = self.encode_numpy(x0).astype(np.float64)
        ops = self.get_affine_operators()
        acts = np.asarray(action_seq, dtype=np.int64)
        for t in range(acts.shape[1]):
            z_next = np.empty_like(z)
            for a, op in ops.items():
                mask = acts[:, t] == a
                if np.any(mask):
                    z_next[mask] = op.a * z[mask] + op.b
            z = z_next
        return z

    def infer_operator_two_pairs(
        self,
        x0_a: np.ndarray,
        x1_a: np.ndarray,
        x0_b: np.ndarray,
        x1_b: np.ndarray,
        min_sep: float = 0.15,
    ) -> Optional[AffineOperator]:
        """Two-pair relational transfer in learned canonical coordinate (zero evaluator truth)."""
        self._require_fitted()
        z0a = float(self.encode_numpy(np.asarray(x0_a, dtype=np.float64).reshape(1, -1))[0])
        z1a = float(self.encode_numpy(np.asarray(x1_a, dtype=np.float64).reshape(1, -1))[0])
        z0b = float(self.encode_numpy(np.asarray(x0_b, dtype=np.float64).reshape(1, -1))[0])
        z1b = float(self.encode_numpy(np.asarray(x1_b, dtype=np.float64).reshape(1, -1))[0])
        denom = z0b - z0a
        if abs(denom) < min_sep:
            return None
        slope = (z1b - z1a) / denom
        if slope < self.cfg.a_min:
            return None
        intercept = z1a - slope * z0a
        return AffineOperator(a=float(slope), b=float(intercept))

    def compute_deh_loss(self, obs_ep: torch.Tensor, actions_ep: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Pure functional DEH-CO-JEPA loss (does NOT step any optimizer or mutate parameters)."""
        z_ep = self.encode(obs_ep)
        return compute_deh_loss_from_latent(z_ep, actions_ep, self.slopes(), self.intercepts, self.cfg)

    def compute_loss_dry_run(
        self,
        x0: torch.Tensor,
        a0: torch.Tensor,
        x1: Optional[torch.Tensor] = None,
        a1: Optional[torch.Tensor] = None,
        x2: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward-only DEH-CO-JEPA loss inspection (zero backward, zero optimizer step).

        Accepts either canonical episode tensors (obs_ep: (N, H+1, D), actions_ep: (N, H))
        when x1 is None, or transition tuples (x0, a0, x1[, a1, x2]) for contract compatibility.
        """
        with torch.no_grad():
            if x1 is None:
                obs_ep, actions_ep = x0, a0
            elif a1 is not None and x2 is not None:
                obs_ep = torch.stack([x0, x1, x2], dim=1)
                actions_ep = torch.stack([a0, a1], dim=1)
            else:
                obs_ep = torch.stack([x0, x1], dim=1)
                actions_ep = a0.unsqueeze(1)
            return self.compute_deh_loss(obs_ep, actions_ep)

    def evaluate_observable_metrics(
        self,
        obs_ep: torch.Tensor,
        actions_ep: torch.Tensor,
    ) -> Dict[str, Any]:
        """Observable-only certification metrics on D_select / D_cert (ZERO evaluator truth)."""
        with torch.no_grad():
            if actions_ep.shape[1] < 3:
                return {"valid": False, "reason": "horizon_below_3_for_comp3_cert"}
            a_flat = actions_ep.reshape(-1)
            missing = [a for a in range(self.cfg.n_actions) if not torch.any(a_flat == a)]
            if missing:
                return {"valid": False, "reason": f"missing_actions:{missing}"}
            terms = self.compute_deh_loss(obs_ep, actions_ep)
            z_ep = self.encode(obs_ep)
            z1_var = float(torch.var(z_ep[:, 1:], unbiased=False).item())
            z3_var = float(torch.var(z_ep[:, 3:], unbiased=False).item())
            # 3-step action-blind linear baseline E_null_3 (scale/shift invariant, immune to static persistence)
            z0_3 = z_ep[:, :-3].reshape(-1)
            z3_3 = z_ep[:, 3:].reshape(-1)
            z0_3c = z0_3 - torch.mean(z0_3)
            z3_3c = z3_3 - torch.mean(z3_3)
            alpha3 = torch.mean(z0_3c * z3_3c) / (torch.mean(z0_3c ** 2) + self.cfg.ridge_null)
            e_null_3 = float(
                (torch.mean((z3_3c - alpha3 * z0_3c) ** 2) + self.cfg.ridge_null * (alpha3 ** 2)).item()
            )
            e_act = float(terms["e_act"].item())
            e_comp3 = float(terms["e_comp3"].item())
            e_null = float(terms["e_null"].item())
            e_no_state = float(terms["e_no_state"].item())
            kurt_z = float(terms["kurt_z"].item())
            deh_loss = float(terms["loss"].item())
            if min(e_null, e_no_state, e_null_3, z1_var, z3_var) < 1e-10 or not math.isfinite(deh_loss):
                return {"valid": False, "reason": "degenerate_observable_denominator"}
            r_null = e_act / e_null
            r_no_state = e_act / e_no_state
            r_comp3_null = e_comp3 / e_null_3
            frac_action_var = e_null / z1_var
            frac_state_var = e_no_state / z1_var
            r2_1step = 1.0 - (e_act / z1_var)
            r2_comp3 = 1.0 - (e_comp3 / z3_var)
            approved = (
                r_null <= self.cfg.cert_max_r_null
                and r_no_state <= self.cfg.cert_max_r_no_state
                and r_comp3_null <= self.cfg.cert_max_r_comp3_null
                and frac_action_var >= self.cfg.cert_min_frac_action_var
                and frac_state_var >= self.cfg.cert_min_frac_state_var
                and r2_1step >= self.cfg.cert_min_r2_1step
                and r2_comp3 >= self.cfg.cert_min_r2_comp3
                and kurt_z <= self.cfg.cert_max_kurt
            )
            return {
                "valid": True,
                "approved": bool(approved),
                "deh_loss": deh_loss,
                "r_null": r_null,
                "r_no_state": r_no_state,
                "r_comp3_null": r_comp3_null,
                "frac_action_var": frac_action_var,
                "frac_state_var": frac_state_var,
                "r2_1step": r2_1step,
                "r2_comp3": r2_comp3,
                "kurt_z": kurt_z,
            }

    def train_step(self, *args: Any, **kwargs: Any) -> None:
        if GRADIENT_LOCK_G_MIXDOG_05:
            raise PermissionError(
                "G-MIXDOG-05 is LOCKED (approval_state=PROPOSED_PENDING_USER_APPROVAL). "
                "Zero gradient steps are authorized."
            )
        raise RuntimeError("Use fit_episodes() after explicit unlock and budget registration.")

    def _unavailable_diag(self, reason: str, executed_steps: int = 0) -> NeuralFitDiagnostics:
        self.fitted_ = False
        self.reset_parameters_deterministic(self.cfg.learner_seed)
        diag = NeuralFitDiagnostics(
            status="UNAVAILABLE",
            reason=reason,
            executed_steps=executed_steps,
            selected_start=-1,
            select_deh_loss=float("nan"),
            cert_r_null=float("nan"),
            cert_r_no_state=float("nan"),
            cert_r_comp3_null=float("nan"),
            cert_frac_action_var=float("nan"),
            cert_frac_state_var=float("nan"),
            cert_deh_loss=float("nan"),
            cert_r2_1step=float("nan"),
            cert_r2_comp3=float("nan"),
            cert_kurt_z=float("nan"),
        )
        self.diagnostics_ = diag
        return diag

    def fit_episodes(
        self,
        batch: EpisodeBatch,
        max_steps_budget: Optional[int] = None,
        pre_step_guard: Optional[Callable[[], None]] = None,
    ) -> NeuralFitDiagnostics:
        """Full post-approval DEH-CO-JEPA training & observable certification pipeline.

        HARD-LOCKED while GRADIENT_LOCK_G_MIXDOG_05 is True (0 executed steps).
        """
        if GRADIENT_LOCK_G_MIXDOG_05:
            raise PermissionError(
                "G-MIXDOG-05 is LOCKED (approval_state=PROPOSED_PENDING_USER_APPROVAL). "
                "Zero gradient steps are authorized."
            )
        # Clear any stale state before fitting
        self.fitted_ = False
        self.diagnostics_ = None
        self.start_histories_ = []
        if batch.n_episodes < 15 or batch.horizon < 3 or float(np.std(batch.obs)) < 1e-8:
            return self._unavailable_diag("insufficient_or_degenerate_batch")

        b_tr, b_sel, b_cert = _split_episodes_60_20_20(batch)
        x_tr = torch.as_tensor(b_tr.obs, dtype=torch.float32)
        a_tr = torch.as_tensor(b_tr.actions, dtype=torch.long)
        x_sel = torch.as_tensor(b_sel.obs, dtype=torch.float32)
        a_sel = torch.as_tensor(b_sel.actions, dtype=torch.long)
        x_cert = torch.as_tensor(b_cert.obs, dtype=torch.float32)
        a_cert = torch.as_tensor(b_cert.actions, dtype=torch.long)

        for split_name, a_sp in (("D_train", a_tr), ("D_select", a_sel), ("D_cert", a_cert)):
            if any(not torch.any(a_sp == a) for a in range(self.cfg.n_actions)):
                return self._unavailable_diag(f"missing_action_in_{split_name}")

        steps_per_start = self.cfg.n_steps
        if max_steps_budget is not None:
            steps_per_start = min(steps_per_start, max(0, max_steps_budget // max(1, self.cfg.n_starts)))

        best_state: Optional[Dict[str, torch.Tensor]] = None
        best_sel_loss = float("inf")
        best_start = -1
        total_steps = 0
        sample_steps = {1, 50, 100, 150, 200, 250, 300, steps_per_start}

        for start_idx in range(self.cfg.n_starts):
            init_seed = self.cfg.learner_seed + 97 * start_idx
            self.reset_parameters_deterministic(init_seed)
            init_flat = torch.cat([p.detach().reshape(-1).clone() for p in self.parameters()])
            # opt_cojepa owns EXCLUSIVELY encoder + Aff+(1) operator parameters
            opt_cojepa = torch.optim.AdamW(
                list(self.parameters()),
                lr=self.cfg.lr,
                weight_decay=self.cfg.weight_decay,
            )
            loss_trace: List[Dict[str, float]] = []
            max_grad_norm = 0.0
            start_steps = 0
            last_terms: Dict[str, float] = {}
            for step_i in range(1, steps_per_start + 1):
                opt_cojepa.zero_grad(set_to_none=True)
                out = self.compute_deh_loss(x_tr, a_tr)
                out["loss"].backward()
                gnorm = float(torch.nn.utils.clip_grad_norm_(self.parameters(), self.cfg.grad_clip_norm).item())
                if math.isfinite(gnorm) and gnorm > max_grad_norm:
                    max_grad_norm = gnorm
                if pre_step_guard is not None:
                    pre_step_guard()
                opt_cojepa.step()
                start_steps += 1
                total_steps += 1
                _record_executed_steps(1)
                if step_i in sample_steps:
                    loss_trace.append(
                        {
                            "step": float(step_i),
                            "loss": float(out["loss"].item()),
                            "e_act": float(out["e_act"].item()),
                            "e_null": float(out["e_null"].item()),
                            "e_no_state": float(out["e_no_state"].item()),
                            "loss_hinge": float(out["loss_hinge"].item()),
                            "kurt_z": float(out["kurt_z"].item()),
                            "grad_norm": gnorm,
                        }
                    )
                if step_i == steps_per_start:
                    last_terms = {k: float(v.item()) for k, v in out.items()}

            final_flat = torch.cat([p.detach().reshape(-1) for p in self.parameters()])
            param_delta_l2 = float(torch.norm(final_flat - init_flat).item())
            sel_metrics = self.evaluate_observable_metrics(x_sel, a_sel)
            is_valid_sel = bool(sel_metrics["valid"])
            if is_valid_sel and sel_metrics["deh_loss"] < best_sel_loss:
                best_sel_loss = float(sel_metrics["deh_loss"])
                best_start = start_idx
                best_state = {k: v.detach().clone() for k, v in self.state_dict().items()}

            self.start_histories_.append(
                {
                    "start_idx": start_idx,
                    "init_seed": init_seed,
                    "executed_steps": start_steps,
                    "param_delta_l2": param_delta_l2,
                    "max_grad_norm": max_grad_norm,
                    "loss_trace": loss_trace,
                    "final_train_terms": last_terms,
                    "select_metrics": sel_metrics,
                    "selected": False,
                }
            )

        if best_start >= 0:
            self.start_histories_[best_start]["selected"] = True

        if best_state is None:
            return self._unavailable_diag("no_valid_selection_start", executed_steps=total_steps)

        self.load_state_dict(best_state)
        cert = self.evaluate_observable_metrics(x_cert, a_cert)
        if not cert["valid"]:
            return self._unavailable_diag(str(cert["reason"]), executed_steps=total_steps)

        status = "APPROVED" if cert["approved"] else "ABSTAIN"
        self.fitted_ = True
        diag = NeuralFitDiagnostics(
            status=status,
            reason="certified_observable" if cert["approved"] else "failed_observable_cert_gate",
            executed_steps=total_steps,
            selected_start=best_start,
            select_deh_loss=best_sel_loss,
            cert_r_null=float(cert["r_null"]),
            cert_r_no_state=float(cert["r_no_state"]),
            cert_r_comp3_null=float(cert["r_comp3_null"]),
            cert_frac_action_var=float(cert["frac_action_var"]),
            cert_frac_state_var=float(cert["frac_state_var"]),
            cert_deh_loss=float(cert["deh_loss"]),
            cert_r2_1step=float(cert["r2_1step"]),
            cert_r2_comp3=float(cert["r2_comp3"]),
            cert_kurt_z=float(cert["kurt_z"]),
        )
        self.diagnostics_ = diag
        return diag

