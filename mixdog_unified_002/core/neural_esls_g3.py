from __future__ import annotations

"""Proposed G-MIXDOG-03 Neural ESLS Core (0-Gradient Pre-Execution Frozen Design).

Fixes all UFR-001 G-MIXDOG-02 neural bottlenecks structurally:
  1. Lossless full-rank representation: code_dim >= obs_dim (default 20D = 16D full obs-grounded + 4D
     innovation projection, eliminating G2-H1 s1 loss and y_bg compression trade-off).
  2. Zero human block indices: downstream few-shot learning uses ContinuousSpectralMetricLearner on
     the unsupervised canonical innovation spectrum (Theorem U2-M1).
  3. Live closed-loop predictive tilt head: operates on detached base_prediction (zero grad to encoder),
     AND actively corrects evaluated predictions + drives active epistemic inquiry disagreement!
  4. Strict 3-way runtime optimizer ownership guard + GradientAuthorityLedger lease gate.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .gradient_ledger import ActiveLease, GradientAuthorizationError, require_active_lease

OWNER_GROUNDED = "shared_grounded"
OWNER_LIVE_TILT = "live_tilt"
OWNER_Y_READOUT = "y_readout"


class _LivePredictiveTiltG3(nn.Module):
    """Active additive predictive-space tilt head that directly feeds evaluated predictions."""

    def __init__(self, obs_dim: int, action_dim: int, hidden: int = 24) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + action_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, obs_dim),
        )
        # Initialize near zero so initial prediction equals base predictor cleanly
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, base_pred_detached: torch.Tensor, a_t: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([base_pred_detached, a_t], dim=-1))


class NeuralESLSG3(nn.Module):
    """Lossless full-rank Neural ESLS JEPA with live closed-loop tilt and 3-way gradient isolation."""

    def __init__(
        self,
        obs_dim: int = 16,
        action_dim: int = 4,
        latent_dim: int = 40,
        code_dim: int = 20,
        y_dim: int = 1,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if code_dim < obs_dim:
            raise ValueError(f"Lossless full-rank contract requires code_dim ({code_dim}) >= obs_dim ({obs_dim})")
        torch.manual_seed(int(seed))
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.latent_dim = int(latent_dim)
        self.code_dim = int(code_dim)
        self.y_dim = int(y_dim)
        self.model_gradient_steps: int = 0

        # Shared observable-grounded encoder (ZERO context_ids, ZERO y)
        self.enc_in = nn.Linear(obs_dim, latent_dim)
        self.enc_ln = nn.LayerNorm(latent_dim)
        self.enc_hidden = nn.Linear(latent_dim, latent_dim)

        # Lossless full-rank representation head (rank >= obs_dim, invertible-regularized via obs decoder)
        self.code_head = nn.Linear(latent_dim, code_dim)
        self.obs_reconstruct = nn.Linear(code_dim, obs_dim)

        # Observable predictive dynamics head: (code, action) -> O_{t+1}
        self.dyn_head = nn.Sequential(
            nn.Linear(code_dim + action_dim, latent_dim),
            nn.Tanh(),
            nn.Linear(latent_dim, obs_dim),
        )
        # Innovation residual predictor on full-rank code (trained against prior-bank unexplained residual)
        self.innov_head = nn.Linear(code_dim, obs_dim)

        # Live predictive tilt head (strictly isolated owner; actively summed into evaluated prediction)
        self.live_tilt = _LivePredictiveTiltG3(obs_dim, action_dim, hidden=24)

        # Optional detached y linear readout (strictly isolated owner)
        self.y_readout = nn.Linear(code_dim, y_dim)

    def shared_grounded_parameters(self) -> List[nn.Parameter]:
        return (
            list(self.enc_in.parameters())
            + list(self.enc_ln.parameters())
            + list(self.enc_hidden.parameters())
            + list(self.code_head.parameters())
            + list(self.obs_reconstruct.parameters())
            + list(self.dyn_head.parameters())
            + list(self.innov_head.parameters())
        )

    def live_tilt_parameters(self) -> List[nn.Parameter]:
        return list(self.live_tilt.parameters())

    def y_readout_parameters(self) -> List[nn.Parameter]:
        return list(self.y_readout.parameters())

    def owner_parameter_ids(self) -> Dict[str, set]:
        return {
            OWNER_GROUNDED: {id(p) for p in self.shared_grounded_parameters()},
            OWNER_LIVE_TILT: {id(p) for p in self.live_tilt_parameters()},
            OWNER_Y_READOUT: {id(p) for p in self.y_readout_parameters()},
        }

    def encode(self, o_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h0 = torch.tanh(self.enc_ln(self.enc_in(o_t)))
        h = h0 + 0.5 * torch.tanh(self.enc_hidden(h0))
        code = self.code_head(h)
        return h, code

    def forward(self, o_t: torch.Tensor, a_t: torch.Tensor, use_live_tilt: bool = True) -> Dict[str, torch.Tensor]:
        """Forward pass using strictly observable (O_t, A_t) with live closed-loop tilt output."""
        h, code = self.encode(o_t)
        o_rec = self.obs_reconstruct(code)
        base_pred = self.dyn_head(torch.cat([code, a_t], dim=-1))
        innov_pred = self.innov_head(code)
        tilt_delta = self.live_tilt(base_pred.detach(), a_t)
        # Live closed-loop tilt actively contributes to evaluated prediction while preserving encoder detach!
        live_pred = (base_pred.detach() + tilt_delta) if use_live_tilt else base_pred.detach()
        y_pred = self.y_readout(code.detach())
        return {
            "h": h,
            "code": code,
            "o_rec": o_rec,
            "base_pred": base_pred,
            "innov_pred": innov_pred,
            "tilt_delta": tilt_delta,
            "live_pred": live_pred,
            "y_pred": y_pred,
        }

    def compute_losses(
        self,
        o_t: torch.Tensor,
        a_t: torch.Tensor,
        o_next: torch.Tensor,
        innov_target: Optional[torch.Tensor] = None,
        y_target: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        out = self.forward(o_t, a_t, use_live_tilt=True)
        loss_dyn = F.mse_loss(out["base_pred"], o_next)
        # Lossless sufficiency regularizer: code must invertibly reconstruct O_t (prevents s1/y_bg collapse!)
        loss_rec = F.mse_loss(out["o_rec"], o_t)
        loss_innov = (
            F.mse_loss(out["innov_pred"], innov_target)
            if innov_target is not None
            else torch.zeros((), dtype=o_t.dtype, device=o_t.device)
        )
        # Covariance decorrelation regularizer for well-conditioned full-rank code
        zc = out["code"] - out["code"].mean(dim=0, keepdim=True)
        cov = (zc.T @ zc) / max(zc.shape[0] - 1, 1)
        off_diag = cov - torch.diag(torch.diag(cov))
        loss_cov = (off_diag ** 2).mean()

        loss_grounded = loss_dyn + 0.5 * loss_rec + 0.5 * loss_innov + 0.02 * loss_cov
        loss_tilt = F.mse_loss(out["live_pred"], o_next)
        loss_y = (
            F.mse_loss(out["y_pred"], y_target)
            if y_target is not None
            else torch.zeros((), dtype=o_t.dtype, device=o_t.device)
        )
        return {
            OWNER_GROUNDED: loss_grounded,
            OWNER_LIVE_TILT: loss_tilt,
            OWNER_Y_READOUT: loss_y,
        }

    def _assert_optimizer_ownership(self, optimizer: torch.optim.Optimizer, owner: str) -> None:
        allowed = self.owner_parameter_ids().get(owner)
        if allowed is None:
            raise GradientAuthorizationError(f"Unknown gradient owner {owner!r}")
        for group in optimizer.param_groups:
            for p in group["params"]:
                if id(p) not in allowed:
                    raise GradientAuthorizationError(
                        f"Cross-owner optimizer wiring blocked: parameter not owned by {owner!r}"
                    )

    def train_step(
        self,
        lease: Optional[ActiveLease],
        path_id: str,
        model_tag: str,
        owner: str,
        optimizer: torch.optim.Optimizer,
        o_t: torch.Tensor,
        a_t: torch.Tensor,
        o_next: torch.Tensor,
        innov_target: Optional[torch.Tensor] = None,
        y_target: Optional[torch.Tensor] = None,
    ) -> float:
        """Gated single optimizer step with strict runtime lease + 3-way ownership enforcement."""
        active = require_active_lease(lease, path_id=path_id)
        self._assert_optimizer_ownership(optimizer, owner)
        active.consume_step(model_tag=model_tag)

        optimizer.zero_grad(set_to_none=True)
        losses = self.compute_losses(o_t, a_t, o_next, innov_target=innov_target, y_target=y_target)
        loss = losses[owner]
        loss.backward()
        optimizer.step()
        self.model_gradient_steps += 1
        return float(loss.detach().item())

    def audit_zero_grad_ownership(
        self,
        o_t: torch.Tensor,
        a_t: torch.Tensor,
        o_next: torch.Tensor,
        y_target: torch.Tensor,
    ) -> Dict[str, object]:
        """0-step static ownership audit verifying tilt & y losses produce exact 0.0 grad on shared encoder."""
        self.zero_grad(set_to_none=True)
        losses = self.compute_losses(o_t, a_t, o_next, y_target=y_target)

        losses[OWNER_LIVE_TILT].backward(retain_graph=True)
        max_tilt_to_enc = max(
            (float(p.grad.abs().max().item()) for p in self.shared_grounded_parameters() if p.grad is not None),
            default=0.0,
        )
        max_tilt_to_y = max(
            (float(p.grad.abs().max().item()) for p in self.y_readout_parameters() if p.grad is not None),
            default=0.0,
        )
        max_tilt_own = max(
            (float(p.grad.abs().max().item()) for p in self.live_tilt_parameters() if p.grad is not None),
            default=0.0,
        )

        self.zero_grad(set_to_none=True)
        losses[OWNER_Y_READOUT].backward()
        max_y_to_enc = max(
            (float(p.grad.abs().max().item()) for p in self.shared_grounded_parameters() if p.grad is not None),
            default=0.0,
        )
        max_y_to_tilt = max(
            (float(p.grad.abs().max().item()) for p in self.live_tilt_parameters() if p.grad is not None),
            default=0.0,
        )
        self.zero_grad(set_to_none=True)

        ok = (
            max_tilt_to_enc == 0.0
            and max_tilt_to_y == 0.0
            and max_y_to_enc == 0.0
            and max_y_to_tilt == 0.0
            and max_tilt_own > 0.0
        )
        return {
            "ok": ok,
            "max_tilt_to_enc": max_tilt_to_enc,
            "max_tilt_to_y": max_tilt_to_y,
            "max_y_to_enc": max_y_to_enc,
            "max_y_to_tilt": max_y_to_tilt,
            "live_tilt_own_grad_norm": max_tilt_own,
            "model_gradient_steps": self.model_gradient_steps,
        }
