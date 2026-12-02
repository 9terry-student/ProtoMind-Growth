"""Phase 1B Neural CO-JEPA (G-MIXDOG-05) — LOCKED / ZERO STEPS EXECUTED.

Provides the exact differentiable PyTorch architecture corresponding to the
CO-JEPA mathematical objective (docs/02) for future Phase 1B evaluation of
sensory-support extrapolation beyond local Nystrom RBF kernels (Counterexample C5).

AUTHORITY LOCK:
- G-MIXDOG-05 is NOT approved for execution.
- Any attempt to invoke training or optimizer steps raises PermissionError.
"""

from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn as nn


GRADIENT_LOCK_G_MIXDOG_05: bool = True
EXECUTED_GRADIENT_STEPS_G_MIXDOG_05: int = 0


@dataclass(frozen=True)
class NeuralCOJEPAConfig:
    obs_dim: int
    n_actions: int
    hidden_dim: int = 64
    eta_floor: float = 1e-3
    comp_weight: float = 0.5
    a_min: float = 0.05


class NeuralCOJEPAG5(nn.Module):
    """Differentiable Neural CO-JEPA encoder + orientation-preserving affine operators."""

    def __init__(self, cfg: NeuralCOJEPAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = nn.Sequential(
            nn.Linear(cfg.obs_dim, cfg.hidden_dim),
            nn.SiLU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.SiLU(),
            nn.Linear(cfg.hidden_dim, 1),
        )
        # Positive slopes via softplus + a_min (orientation-preserving Aff+(1))
        self.raw_slopes = nn.Parameter(torch.zeros(cfg.n_actions))
        self.intercepts = nn.Parameter(torch.zeros(cfg.n_actions))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x).squeeze(-1)

    def slopes(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self.raw_slopes) + self.cfg.a_min

    def apply_operator(self, z: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        a_val = self.slopes()[actions]
        b_val = self.intercepts[actions]
        return a_val * z + b_val

    def compute_loss_dry_run(
        self,
        x0: torch.Tensor,
        a0: torch.Tensor,
        x1: torch.Tensor,
        a1: torch.Tensor | None = None,
        x2: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward-only loss inspection (zero backward, zero optimizer step)."""
        with torch.no_grad():
            z0 = self.encode(x0)
            z1 = self.encode(x1)
            z_mean = z0.mean()
            z_std = z0.std().clamp_min(1e-6)
            z0_n = (z0 - z_mean) / z_std
            z1_n = (z1 - z_mean) / z_std

            pred1 = self.apply_operator(z0_n, a0)
            e_act = torch.mean((z1_n - pred1) ** 2)

            # Optimal 1D action-blind null residual
            z0_c = z0_n - z0_n.mean()
            z1_c = z1_n - z1_n.mean()
            slope_null = torch.mean(z0_c * z1_c) / (torch.mean(z0_c ** 2) + 1e-8)
            e_null = torch.mean((z1_c - slope_null * z0_c) ** 2)

            # State-blind action-conditional variance
            e_nost_sum = torch.tensor(0.0, dtype=z1_n.dtype)
            for a in range(self.cfg.n_actions):
                mask = a0 == a
                if mask.any():
                    za = z1_n[mask]
                    e_nost_sum = e_nost_sum + torch.sum((za - za.mean()) ** 2)
            e_no_state = e_nost_sum / float(z1_n.numel())

            e_comp = torch.tensor(0.0, dtype=z1_n.dtype)
            if a1 is not None and x2 is not None:
                z2_n = (self.encode(x2) - z_mean) / z_std
                pred2 = self.apply_operator(pred1, a1)
                e_comp = torch.mean((z2_n - pred2) ** 2)

            eta = self.cfg.eta_floor
            loss = (e_act + self.cfg.comp_weight * e_comp) * (
                1.0 / (e_null + eta) + 1.0 / (e_no_state + eta)
            )
            return {
                "loss": loss,
                "e_act": e_act,
                "e_null": e_null,
                "e_no_state": e_no_state,
                "e_comp": e_comp,
            }

    def train_step(self, *args, **kwargs) -> None:
        if GRADIENT_LOCK_G_MIXDOG_05:
            raise PermissionError(
                "G-MIXDOG-05 is LOCKED (approval_state=PROPOSED_PENDING_PHASE1A_EVIDENCE_AND_USER_APPROVAL). "
                "Zero gradient steps are authorized."
            )
        raise RuntimeError("Unreachable while lock is active.")
