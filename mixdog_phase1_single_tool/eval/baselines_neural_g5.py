"""Phase 1B matched-budget neural competitor baselines for G-MIXDOG-05 (LOCKED / 0 STEPS).

Competitor arms sharing the 60/20/20 episode split, fixed learner RNG seed (1100501),
and optimizer step budget (2 starts x 350 steps = 700 steps) with core.neural_co_jepa_g5:
1. NeuralSIGRegJEPA: Identical ResidualSiLUEncoder + Aff+(1) operators (1,464 params) +
   1D Epps-Pulley characteristic-function Gaussian regularizer (LeJEPA / Balestriero & LeCun, 2025).
2. NeuralIDMJEPA: Identical ResidualSiLUEncoder + Aff+(1) operators + 2-step Endpoint
   Inverse-Dynamics classifier head (1,956 params total; EP-IDM / Toso et al., 2026) + var anchor.
3. NeuralDirectMLP: End-to-end observation-space residual MLP transition predictor (1,930 params;
   1- and 2-step observation prediction loss; x_{t+1} = x_t + MLP([x_t, one_hot(a_t)])).

AUTHORITY LOCK:
- All training methods dynamically check core.neural_co_jepa_g5.GRADIENT_LOCK_G_MIXDOG_05.
- Zero gradient steps are executed without explicit user approval.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mixdog_phase1_single_tool.core import neural_co_jepa_g5 as _g5_core
from mixdog_phase1_single_tool.core.neural_co_jepa_g5 import (
    LEARNER_FIXED_SEED_G5,
    ResidualSiLUEncoder,
    _init_linear_deterministic,
    _record_executed_steps,
    _split_episodes_60_20_20,
)
from mixdog_phase1_single_tool.core.types import AffineOperator, EpisodeBatch


def _epps_pulley_1d_gaussian_loss(z_flat: torch.Tensor, t_grid: torch.Tensor, w_grid: torch.Tensor) -> torch.Tensor:
    """Exact 1D Epps-Pulley characteristic-function discrepancy against N(0, 1) (LeJEPA SIGReg).

    L_EP(z) = integral |phi_hat_z(t) - exp(-t^2 / 2)|^2 exp(-t^2 / 2) dt
    """
    tz = z_flat.unsqueeze(1) * t_grid.unsqueeze(0)  # (N, M)
    real_hat = torch.mean(torch.cos(tz), dim=0)
    imag_hat = torch.mean(torch.sin(tz), dim=0)
    target = torch.exp(-0.5 * (t_grid ** 2))
    sq_diff = (real_hat - target) ** 2 + (imag_hat ** 2)
    return torch.sum(w_grid * sq_diff)


@dataclass(frozen=True)
class NeuralBaselineConfig:
    obs_dim: int
    n_actions: int
    hidden_dim: int = 32
    w_comp2: float = 0.5
    w_comp3: float = 0.25
    a_min: float = 0.05
    lam_sigreg: float = 2.0
    lam_idm: float = 0.5
    lam_var_anchor: float = 1.0
    eps_hinge: float = 1e-6
    lr: float = 3e-3
    weight_decay: float = 1e-4
    grad_clip_norm: float = 5.0
    n_steps: int = 350
    n_starts: int = 2
    learner_seed: int = LEARNER_FIXED_SEED_G5


def _validate_and_split_for_baseline(
    batch: EpisodeBatch,
    n_actions: int,
) -> Tuple[Optional[str], Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]]:
    if batch.n_episodes < 15 or batch.horizon < 3 or float(np.std(batch.obs)) < 1e-8:
        return "insufficient_or_degenerate_batch", None
    b_tr, b_sel, b_cert = _split_episodes_60_20_20(batch)
    x_tr, a_tr = torch.as_tensor(b_tr.obs, dtype=torch.float32), torch.as_tensor(b_tr.actions, dtype=torch.long)
    x_sel, a_sel = torch.as_tensor(b_sel.obs, dtype=torch.float32), torch.as_tensor(b_sel.actions, dtype=torch.long)
    a_cert = torch.as_tensor(b_cert.actions, dtype=torch.long)
    for split_name, a_sp in (("D_train", a_tr), ("D_select", a_sel), ("D_cert", a_cert)):
        if any(not torch.any(a_sp == a) for a in range(n_actions)):
            return f"missing_action_in_{split_name}", None
    return None, (x_tr, a_tr, x_sel, a_sel)


def _fit_competitor_locked(
    mod: nn.Module,
    cfg: NeuralBaselineConfig,
    batch: EpisodeBatch,
    max_steps_budget: Optional[int],
    arm_name: str,
    pre_step_guard: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    if _g5_core.GRADIENT_LOCK_G_MIXDOG_05:
        raise PermissionError(f"G-MIXDOG-05 is LOCKED. Zero gradient steps are authorized for {arm_name}.")
    mod.fitted_ = False
    mod.start_histories_ = []
    err, splits = _validate_and_split_for_baseline(batch, cfg.n_actions)
    if err is not None or splits is None:
        mod.reset_parameters_deterministic(cfg.learner_seed)
        return {"status": "UNAVAILABLE", "reason": str(err), "executed_steps": 0, "select_loss": float("nan")}

    x_tr, a_tr, x_sel, a_sel = splits
    steps_per = cfg.n_steps
    if max_steps_budget is not None:
        steps_per = min(steps_per, max(0, max_steps_budget // max(1, cfg.n_starts)))
    best_loss, best_state, best_start, total = float("inf"), None, -1, 0
    sample_steps = {1, 50, 100, 150, 200, 250, 300, steps_per}

    for s_idx in range(cfg.n_starts):
        init_seed = cfg.learner_seed + 97 * s_idx
        mod.reset_parameters_deterministic(init_seed)
        init_flat = torch.cat([p.detach().reshape(-1).clone() for p in mod.parameters()])
        opt = torch.optim.AdamW(list(mod.parameters()), lr=cfg.lr, weight_decay=cfg.weight_decay)
        loss_trace: List[Dict[str, float]] = []
        max_grad_norm = 0.0
        start_steps = 0
        last_terms: Dict[str, float] = {}
        for step_i in range(1, steps_per + 1):
            opt.zero_grad(set_to_none=True)
            out = mod.compute_loss(x_tr, a_tr)
            out["loss"].backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(mod.parameters(), cfg.grad_clip_norm).item())
            if math.isfinite(gnorm) and gnorm > max_grad_norm:
                max_grad_norm = gnorm
            if pre_step_guard is not None:
                pre_step_guard()
            opt.step()
            start_steps += 1
            total += 1
            _record_executed_steps(1)
            if step_i in sample_steps:
                loss_trace.append(
                    {"step": float(step_i), "loss": float(out["loss"].item()), "grad_norm": gnorm}
                )
            if step_i == steps_per:
                last_terms = {k: float(v.item()) for k, v in out.items()}

        final_flat = torch.cat([p.detach().reshape(-1) for p in mod.parameters()])
        param_delta_l2 = float(torch.norm(final_flat - init_flat).item())
        sel_l = float(mod.compute_loss_dry_run(x_sel, a_sel)["loss"].item())
        sel_valid = bool(math.isfinite(sel_l))
        if sel_valid and sel_l < best_loss:
            best_loss = sel_l
            best_start = s_idx
            best_state = {k: v.detach().clone() for k, v in mod.state_dict().items()}
        mod.start_histories_.append(
            {
                "start_idx": s_idx,
                "init_seed": init_seed,
                "executed_steps": start_steps,
                "param_delta_l2": param_delta_l2,
                "max_grad_norm": max_grad_norm,
                "loss_trace": loss_trace,
                "final_train_terms": last_terms,
                "select_loss": sel_l,
                "select_valid": sel_valid,
                "selected": False,
            }
        )

    if best_start >= 0:
        mod.start_histories_[best_start]["selected"] = True

    if best_state is None:
        mod.reset_parameters_deterministic(cfg.learner_seed)
        return {
            "status": "UNAVAILABLE",
            "reason": "nonfinite_selection_loss",
            "executed_steps": total,
            "selected_start": -1,
            "select_loss": float("nan"),
        }

    mod.load_state_dict(best_state)
    mod.fitted_ = True
    return {
        "status": "FITTED",
        "reason": "ok",
        "executed_steps": total,
        "selected_start": best_start,
        "select_loss": best_loss,
    }


def _aff_plus_prediction_residuals(
    z_ep: torch.Tensor,
    actions_ep: torch.Tensor,
    slopes: torch.Tensor,
    intercepts: torch.Tensor,
    w_comp2: float,
    w_comp3: float,
) -> Dict[str, torch.Tensor]:
    def _apply(z_in: torch.Tensor, act_in: torch.Tensor) -> torch.Tensor:
        return slopes[act_in] * z_in + intercepts[act_in]

    horizon = actions_ep.shape[1]
    p1 = _apply(z_ep[:, :-1], actions_ep)
    e_act = torch.mean((z_ep[:, 1:] - p1) ** 2)
    zero = z_ep.new_zeros(())
    e_comp2 = (
        torch.mean((z_ep[:, 2:] - _apply(p1[:, :-1], actions_ep[:, 1:])) ** 2)
        if horizon >= 2 and w_comp2 > 0.0
        else zero
    )
    e_comp3 = (
        torch.mean((z_ep[:, 3:] - _apply(_apply(p1[:, :-2], actions_ep[:, 1:-1]), actions_ep[:, 2:])) ** 2)
        if horizon >= 3 and w_comp3 > 0.0
        else zero
    )
    return {"e_act": e_act, "e_comp2": e_comp2, "e_comp3": e_comp3, "e_pred": e_act + w_comp2 * e_comp2 + w_comp3 * e_comp3}


class NeuralSIGRegJEPA(nn.Module):
    """Matched-encoder competitor: Aff+(1) JEPA + 1D Epps-Pulley SIGReg N(0,1) regularizer."""

    def __init__(self, cfg: NeuralBaselineConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = ResidualSiLUEncoder(cfg.obs_dim, cfg.hidden_dim, init_seed=cfg.learner_seed)
        init_raw = math.log(math.expm1(max(1e-6, 1.0 - cfg.a_min)))
        self.raw_slopes = nn.Parameter(torch.full((cfg.n_actions,), init_raw, dtype=torch.float32))
        self.intercepts = nn.Parameter(torch.zeros(cfg.n_actions, dtype=torch.float32))
        t_grid = torch.linspace(-5.0, 5.0, 41, dtype=torch.float32)
        dt = float(t_grid[1] - t_grid[0])
        w_grid = torch.exp(-0.5 * (t_grid ** 2)) * dt
        w_grid[0] *= 0.5
        w_grid[-1] *= 0.5
        self.register_buffer("t_grid", t_grid)
        self.register_buffer("w_grid", w_grid)
        self.fitted_: bool = False

    def reset_parameters_deterministic(self, seed: int) -> None:
        self.encoder.reset_parameters_deterministic(seed)
        init_raw = math.log(math.expm1(max(1e-6, 1.0 - self.cfg.a_min)))
        with torch.no_grad():
            self.raw_slopes.fill_(init_raw)
            self.intercepts.zero_()

    def _require_fitted(self) -> None:
        if not self.fitted_:
            raise RuntimeError("NeuralSIGRegJEPA is not fitted (or last fit returned UNAVAILABLE).")

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def encode_numpy(self, x: np.ndarray) -> np.ndarray:
        self._require_fitted()
        with torch.no_grad():
            return self.encode(torch.as_tensor(x, dtype=self.raw_slopes.dtype)).detach().cpu().numpy().astype(np.float64)

    def slopes(self) -> torch.Tensor:
        return F.softplus(self.raw_slopes) + self.cfg.a_min

    def get_affine_operators(self) -> Dict[int, AffineOperator]:
        self._require_fitted()
        with torch.no_grad():
            sl = self.slopes().detach().cpu().numpy()
            ic = self.intercepts.detach().cpu().numpy()
        return {a: AffineOperator(a=float(sl[a]), b=float(ic[a])) for a in range(self.cfg.n_actions)}

    def rollout_latent_numpy(self, x0: np.ndarray, action_seq: np.ndarray) -> np.ndarray:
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
        return AffineOperator(a=float(slope), b=float(z1a - slope * z0a))

    def compute_loss(self, obs_ep: torch.Tensor, actions_ep: torch.Tensor) -> Dict[str, torch.Tensor]:
        z_ep = self.encode(obs_ep)
        pred = _aff_plus_prediction_residuals(
            z_ep, actions_ep, self.slopes(), self.intercepts, self.cfg.w_comp2, self.cfg.w_comp3
        )
        t_g = self.t_grid.to(dtype=z_ep.dtype, device=z_ep.device)
        w_g = self.w_grid.to(dtype=z_ep.dtype, device=z_ep.device)
        sigreg = _epps_pulley_1d_gaussian_loss(z_ep.reshape(-1), t_g, w_g)
        loss = pred["e_pred"] + self.cfg.lam_sigreg * sigreg
        return {"loss": loss, "e_pred": pred["e_pred"], "e_act": pred["e_act"], "sigreg": sigreg}

    def compute_loss_dry_run(self, obs_ep: torch.Tensor, actions_ep: torch.Tensor) -> Dict[str, torch.Tensor]:
        with torch.no_grad():
            return self.compute_loss(obs_ep, actions_ep)

    def fit_episodes(
        self,
        batch: EpisodeBatch,
        max_steps_budget: Optional[int] = None,
        pre_step_guard: Optional[Callable[[], None]] = None,
    ) -> Dict[str, Any]:
        return _fit_competitor_locked(self, self.cfg, batch, max_steps_budget, "NeuralSIGRegJEPA", pre_step_guard)


class NeuralIDMJEPA(nn.Module):
    """Matched-encoder competitor: Aff+(1) JEPA + 2-step Endpoint Inverse-Dynamics (EP-IDM) + var anchor."""

    def __init__(self, cfg: NeuralBaselineConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = ResidualSiLUEncoder(cfg.obs_dim, cfg.hidden_dim, init_seed=cfg.learner_seed)
        init_raw = math.log(math.expm1(max(1e-6, 1.0 - cfg.a_min)))
        self.raw_slopes = nn.Parameter(torch.full((cfg.n_actions,), init_raw, dtype=torch.float32))
        self.intercepts = nn.Parameter(torch.zeros(cfg.n_actions, dtype=torch.float32))
        self.idm_fc1 = nn.Linear(2, cfg.hidden_dim)
        self.idm_fc2 = nn.Linear(cfg.hidden_dim, 2 * cfg.n_actions)
        self.reset_parameters_deterministic(cfg.learner_seed)
        self.fitted_: bool = False

    def reset_parameters_deterministic(self, seed: int) -> None:
        self.encoder.reset_parameters_deterministic(seed)
        gen = torch.Generator().manual_seed(int(seed) + 17)
        _init_linear_deterministic(self.idm_fc1, gen, gain=1.0)
        _init_linear_deterministic(self.idm_fc2, gen, gain=1.0)
        init_raw = math.log(math.expm1(max(1e-6, 1.0 - self.cfg.a_min)))
        with torch.no_grad():
            self.raw_slopes.fill_(init_raw)
            self.intercepts.zero_()

    def _require_fitted(self) -> None:
        if not self.fitted_:
            raise RuntimeError("NeuralIDMJEPA is not fitted (or last fit returned UNAVAILABLE).")

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def encode_numpy(self, x: np.ndarray) -> np.ndarray:
        self._require_fitted()
        with torch.no_grad():
            return self.encode(torch.as_tensor(x, dtype=self.raw_slopes.dtype)).detach().cpu().numpy().astype(np.float64)

    def slopes(self) -> torch.Tensor:
        return F.softplus(self.raw_slopes) + self.cfg.a_min

    def get_affine_operators(self) -> Dict[int, AffineOperator]:
        self._require_fitted()
        with torch.no_grad():
            sl = self.slopes().detach().cpu().numpy()
            ic = self.intercepts.detach().cpu().numpy()
        return {a: AffineOperator(a=float(sl[a]), b=float(ic[a])) for a in range(self.cfg.n_actions)}

    def rollout_latent_numpy(self, x0: np.ndarray, action_seq: np.ndarray) -> np.ndarray:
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
        return AffineOperator(a=float(slope), b=float(z1a - slope * z0a))

    def compute_loss(self, obs_ep: torch.Tensor, actions_ep: torch.Tensor) -> Dict[str, torch.Tensor]:
        z_ep = self.encode(obs_ep)
        pred = _aff_plus_prediction_residuals(
            z_ep, actions_ep, self.slopes(), self.intercepts, self.cfg.w_comp2, self.cfg.w_comp3
        )
        if actions_ep.shape[1] >= 2:
            z_start = z_ep[:, :-2].reshape(-1)
            z_end = z_ep[:, 2:].reshape(-1)
            pair = torch.stack([z_start, z_end], dim=-1)
            logits = self.idm_fc2(F.silu(self.idm_fc1(pair))).reshape(-1, 2, self.cfg.n_actions)
            ce0 = F.cross_entropy(logits[:, 0, :], actions_ep[:, :-1].reshape(-1))
            ce1 = F.cross_entropy(logits[:, 1, :], actions_ep[:, 1:].reshape(-1))
            idm_loss = 0.5 * (ce0 + ce1)
        else:
            pair = torch.stack([z_ep[:, :-1].reshape(-1), z_ep[:, 1:].reshape(-1)], dim=-1)
            logits = self.idm_fc2(F.silu(self.idm_fc1(pair))).reshape(-1, 2, self.cfg.n_actions)
            idm_loss = F.cross_entropy(logits[:, 0, :], actions_ep.reshape(-1))

        z_flat = z_ep.reshape(-1)
        var_z = torch.mean((z_flat - torch.mean(z_flat)) ** 2)
        var_hinge = F.relu(1.0 - torch.sqrt(var_z + self.cfg.eps_hinge)) ** 2
        loss = pred["e_pred"] + self.cfg.lam_idm * idm_loss + self.cfg.lam_var_anchor * var_hinge
        return {
            "loss": loss,
            "e_pred": pred["e_pred"],
            "e_act": pred["e_act"],
            "idm_loss": idm_loss,
            "var_hinge": var_hinge,
        }

    def compute_loss_dry_run(self, obs_ep: torch.Tensor, actions_ep: torch.Tensor) -> Dict[str, torch.Tensor]:
        with torch.no_grad():
            return self.compute_loss(obs_ep, actions_ep)

    def fit_episodes(
        self,
        batch: EpisodeBatch,
        max_steps_budget: Optional[int] = None,
        pre_step_guard: Optional[Callable[[], None]] = None,
    ) -> Dict[str, Any]:
        return _fit_competitor_locked(self, self.cfg, batch, max_steps_budget, "NeuralIDMJEPA", pre_step_guard)


class NeuralDirectMLP(nn.Module):
    """Observation-space residual MLP transition predictor (x_t, a_t) -> x_{t+1} (1+2-step loss)."""

    def __init__(self, cfg: NeuralBaselineConfig) -> None:
        super().__init__()
        self.cfg = cfg
        in_dim = cfg.obs_dim + cfg.n_actions
        self.fc1 = nn.Linear(in_dim, cfg.hidden_dim)
        self.fc2 = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
        self.fc_out = nn.Linear(cfg.hidden_dim, cfg.obs_dim)
        self.reset_parameters_deterministic(cfg.learner_seed)
        self.fitted_: bool = False

    def reset_parameters_deterministic(self, seed: int) -> None:
        gen = torch.Generator().manual_seed(int(seed) + 31)
        _init_linear_deterministic(self.fc1, gen, gain=1.0)
        _init_linear_deterministic(self.fc2, gen, gain=1.0)
        _init_linear_deterministic(self.fc_out, gen, gain=0.25)

    def _require_fitted(self) -> None:
        if not self.fitted_:
            raise RuntimeError("NeuralDirectMLP is not fitted (or last fit returned UNAVAILABLE).")

    def step_obs(self, x: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        a_oh = F.one_hot(actions, num_classes=self.cfg.n_actions).to(dtype=x.dtype)
        inp = torch.cat([x, a_oh], dim=-1)
        h = F.silu(self.fc1(inp))
        h = F.silu(self.fc2(h))
        return x + self.fc_out(h)

    def predict_obs_rollout(self, x0: np.ndarray, action_seq: np.ndarray) -> np.ndarray:
        """Autoregressive k-step observation rollout (B, k, obs_dim)."""
        self._require_fitted()
        with torch.no_grad():
            cur = torch.as_tensor(x0, dtype=self.fc1.weight.dtype)
            acts = torch.as_tensor(action_seq, dtype=torch.long)
            outs = []
            for t in range(acts.shape[1]):
                cur = self.step_obs(cur, acts[:, t])
                outs.append(cur)
            return torch.stack(outs, dim=1).detach().cpu().numpy().astype(np.float64)

    def compute_loss(self, obs_ep: torch.Tensor, actions_ep: torch.Tensor) -> Dict[str, torch.Tensor]:
        pred1 = self.step_obs(obs_ep[:, :-1], actions_ep)
        e_1step = torch.mean((obs_ep[:, 1:] - pred1) ** 2)
        zero = obs_ep.new_zeros(())
        if actions_ep.shape[1] >= 2 and self.cfg.w_comp2 > 0.0:
            pred2 = self.step_obs(pred1[:, :-1], actions_ep[:, 1:])
            e_2step = torch.mean((obs_ep[:, 2:] - pred2) ** 2)
        else:
            e_2step = zero
        loss = e_1step + self.cfg.w_comp2 * e_2step
        return {"loss": loss, "e_1step": e_1step, "e_2step": e_2step}

    def compute_loss_dry_run(self, obs_ep: torch.Tensor, actions_ep: torch.Tensor) -> Dict[str, torch.Tensor]:
        with torch.no_grad():
            return self.compute_loss(obs_ep, actions_ep)

    def fit_episodes(
        self,
        batch: EpisodeBatch,
        max_steps_budget: Optional[int] = None,
        pre_step_guard: Optional[Callable[[], None]] = None,
    ) -> Dict[str, Any]:
        return _fit_competitor_locked(self, self.cfg, batch, max_steps_budget, "NeuralDirectMLP", pre_step_guard)

