from __future__ import annotations

"""NeuralRKCG4: Proposed Multi-Step Persistent-State Neural-Functional Core for G-MIXDOG-04.

Strictly locked to 0 gradient steps prior to explicit user approval (enforced by GradientAuthorityLedgerV3).
Resolves ALL G-MIXDOG-03 architectural defects:
1. True Multi-Step Recurrent State-Space Encoder (processes T >= 8 trajectories with genuine recurrent
   state transitions h_t -> h_{t+1} via nn.GRU, verifiable non-zero grad on weight_hh_l0!).
2. State-Conditioned Regularized Residual Adapter taking (z_t, base_pred, a_t) instead of only
   (base_pred, a_t) -> removes G3-H3's structural input bottleneck AND supports tested selective
   fine-tuning vs frozen-state adaptation without assuming freezing is always optimal.
3. Bidirectional Neural <-> Functional Coupling: RangeStabilizedSpectralLearner (fixes G3-H2's
   rank-16 overcomplete whitening blow-up!) + EmpiricalFunctionalSynthesizer directly over learned
   neural state z_t + StructuralCooperator!
4. Strict 3-way gradient ownership:
   - OWNER_STATE_GROUNDED: recurrent encoder + observation decoder + multi-step predictive base + innovation head
   - OWNER_STATE_ADAPTER: detached state-conditioned residual adapter (ZERO grad into encoder)
   - OWNER_Y_READOUT: detached optional linear probe (ZERO grad into encoder)
"""

from typing import Dict, Iterable, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .gradient_ledger_v3 import ActiveLease, GradientAuthorizationError, require_active_lease

OWNER_STATE_GROUNDED = "state_grounded"
OWNER_STATE_ADAPTER = "state_adapter"
OWNER_Y_READOUT = "y_readout"


class StateConditionedAdapter(nn.Module):
    """Detached state-conditioned gated residual adapter over (z_t, base_pred, a_t)."""

    def __init__(self, state_dim: int, obs_dim: int, action_dim: int, hidden_dim: int = 32) -> None:
        super().__init__()
        in_dim = state_dim + obs_dim + action_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, obs_dim),
        )
        self.gate = nn.Sequential(
            nn.Linear(in_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, -1.0)

    def forward(self, z_det: torch.Tensor, base_pred_det: torch.Tensor, a_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([z_det, base_pred_det, a_t], dim=-1)
        delta = self.net(x)
        g = torch.sigmoid(self.gate(x))
        return g * delta, g


class NeuralRKCG4(nn.Module):
    """Multi-step persistent-state recurrent JEPA/SSM encoder with strict 3-way gradient ownership."""

    def __init__(
        self,
        obs_dim: int = 8,
        action_dim: int = 4,
        state_dim: int = 20,
        hidden_dim: int = 48,
        seed: int = 0,
    ) -> None:
        super().__init__()
        torch.manual_seed(int(seed))
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.state_dim = int(state_dim)
        self.hidden_dim = int(hidden_dim)

        # OWNER_STATE_GROUNDED: recurrent multi-step state-space encoder + decoders
        self.in_proj = nn.Sequential(
            nn.Linear(obs_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.rnn = nn.GRU(input_size=hidden_dim, hidden_size=state_dim, num_layers=1, batch_first=True)
        self.obs_decoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, obs_dim),
        )
        self.base_predictor = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, obs_dim),
        )
        self.innov_head = nn.Linear(state_dim, obs_dim)

        # OWNER_STATE_ADAPTER: detached state-conditioned residual adapter (fixes G3-H3 input bottleneck)
        self.state_adapter = StateConditionedAdapter(state_dim, obs_dim, action_dim, hidden_dim=32)

        # OWNER_Y_READOUT: detached optional linear readout
        self.y_readout = nn.Linear(state_dim, 1)

        self.model_gradient_steps: int = 0

    def state_grounded_parameters(self) -> Iterable[nn.Parameter]:
        for mod in (self.in_proj, self.rnn, self.obs_decoder, self.base_predictor, self.innov_head):
            yield from mod.parameters()

    def state_adapter_parameters(self) -> Iterable[nn.Parameter]:
        yield from self.state_adapter.parameters()

    def y_readout_parameters(self) -> Iterable[nn.Parameter]:
        yield from self.y_readout.parameters()

    def encode_sequence(self, o_seq: torch.Tensor, a_prev_seq: torch.Tensor) -> torch.Tensor:
        """Process full sequence (B, T, d_o), (B, T, d_a) -> persistent latent states (B, T, state_dim)."""
        x = self.in_proj(torch.cat([o_seq, a_prev_seq], dim=-1))
        z_seq, _ = self.rnn(x)
        return z_seq

    def forward(
        self,
        o_seq: torch.Tensor,
        a_prev_seq: torch.Tensor,
        a_cur_seq: torch.Tensor,
        use_adapter: bool = True,
    ) -> Dict[str, torch.Tensor]:
        z_seq = self.encode_sequence(o_seq, a_prev_seq)
        o_recon = self.obs_decoder(z_seq)
        base_pred = self.base_predictor(torch.cat([z_seq, a_cur_seq], dim=-1))
        innov_pred = self.innov_head(z_seq)
        delta, gate = self.state_adapter(z_seq.detach(), base_pred.detach(), a_cur_seq)
        live_pred = (base_pred.detach() + delta) if use_adapter else base_pred
        y_hat = self.y_readout(z_seq.detach())
        return {
            "z": z_seq,
            "o_recon": o_recon,
            "base_pred": base_pred,
            "innov_pred": innov_pred,
            "adapter_delta": delta,
            "adapter_gate": gate,
            "live_pred": live_pred,
            "y_hat": y_hat,
        }

    def zero_step_ownership_and_recurrence_audit(
        self,
        o_seq: torch.Tensor,
        a_prev_seq: torch.Tensor,
        a_cur_seq: torch.Tensor,
        o_next_seq: torch.Tensor,
        y_dummy: torch.Tensor,
    ) -> Dict[str, object]:
        """Verify 3-way gradient isolation AND non-zero multi-step recurrent grad on rnn.weight_hh_l0 (0 steps!)."""
        assert o_seq.shape[1] >= 2, "Sequence length T must be >= 2 to verify multi-step recurrence"
        self.zero_grad(set_to_none=True)

        # 1. Grounded multi-step loss -> must reach rnn.weight_hh_l0 with non-zero gradient!
        out_g = self.forward(o_seq, a_prev_seq, a_cur_seq, use_adapter=False)
        loss_g = F.mse_loss(out_g["base_pred"], o_next_seq) + 0.5 * F.mse_loss(out_g["o_recon"], o_seq)
        loss_g.backward()
        rnn_hh_grad = float(self.rnn.weight_hh_l0.grad.abs().max().item()) if self.rnn.weight_hh_l0.grad is not None else 0.0
        self.zero_grad(set_to_none=True)

        # 2. Adapter loss -> ZERO grad into encoder or y_readout, positive own grad (after non-zero probe)
        out_a = self.forward(o_seq, a_prev_seq, a_cur_seq, use_adapter=True)
        loss_a = F.mse_loss(out_a["live_pred"], o_next_seq)
        loss_a.backward()
        max_ad_to_enc = max(
            (float(p.grad.abs().max().item()) for p in self.state_grounded_parameters() if p.grad is not None),
            default=0.0,
        )
        max_ad_to_y = max(
            (float(p.grad.abs().max().item()) for p in self.y_readout_parameters() if p.grad is not None),
            default=0.0,
        )
        own_ad_grad = max(
            (float(p.grad.abs().max().item()) for p in self.state_adapter_parameters() if p.grad is not None),
            default=0.0,
        )
        self.zero_grad(set_to_none=True)

        # 3. y_readout loss -> ZERO grad into encoder or adapter
        out_y = self.forward(o_seq, a_prev_seq, a_cur_seq, use_adapter=True)
        loss_y = F.mse_loss(out_y["y_hat"], y_dummy)
        loss_y.backward()
        max_y_to_enc = max(
            (float(p.grad.abs().max().item()) for p in self.state_grounded_parameters() if p.grad is not None),
            default=0.0,
        )
        max_y_to_ad = max(
            (float(p.grad.abs().max().item()) for p in self.state_adapter_parameters() if p.grad is not None),
            default=0.0,
        )
        self.zero_grad(set_to_none=True)

        ok = (
            rnn_hh_grad > 0.0
            and max_ad_to_enc == 0.0
            and max_ad_to_y == 0.0
            and own_ad_grad > 0.0
            and max_y_to_enc == 0.0
            and max_y_to_ad == 0.0
            and self.model_gradient_steps == 0
        )
        return {
            "ok": bool(ok),
            "rnn_weight_hh_grad_max": rnn_hh_grad,
            "max_adapter_to_enc": max_ad_to_enc,
            "max_adapter_to_y": max_ad_to_y,
            "own_adapter_grad_max": own_ad_grad,
            "max_y_to_enc": max_y_to_enc,
            "max_y_to_adapter": max_y_to_ad,
            "model_gradient_steps": self.model_gradient_steps,
        }

    def train_step(
        self,
        lease: Optional[ActiveLease],
        path_id: str,
        model_tag: str,
        owner: str,
        optimizer: torch.optim.Optimizer,
        o_seq: torch.Tensor,
        a_prev_seq: torch.Tensor,
        a_cur_seq: torch.Tensor,
        o_next_seq: torch.Tensor,
        innov_target: Optional[torch.Tensor] = None,
        y_target: Optional[torch.Tensor] = None,
        burn_in: int = 3,
    ) -> float:
        """Single lease-gated gradient step with strict owner parameter verification."""
        active_lease = require_active_lease(lease, path_id=path_id)
        if owner == OWNER_STATE_GROUNDED:
            allowed = set(self.state_grounded_parameters())
        elif owner == OWNER_STATE_ADAPTER:
            allowed = set(self.state_adapter_parameters())
        elif owner == OWNER_Y_READOUT:
            allowed = set(self.y_readout_parameters())
        else:
            raise GradientAuthorizationError(f"unknown gradient owner: {owner!r}")

        for group in optimizer.param_groups:
            for p in group["params"]:
                if p not in allowed:
                    raise GradientAuthorizationError(f"optimizer for owner {owner!r} contains unauthorized parameter")

        optimizer.zero_grad(set_to_none=True)
        out = self.forward(o_seq, a_prev_seq, a_cur_seq, use_adapter=(owner == OWNER_STATE_ADAPTER))

        if owner == OWNER_STATE_GROUNDED:
            loss = (
                F.mse_loss(out["base_pred"][:, burn_in:, :], o_next_seq[:, burn_in:, :])
                + 0.4 * F.mse_loss(out["o_recon"], o_seq)
            )
            if innov_target is not None:
                loss = loss + 0.5 * F.mse_loss(out["innov_pred"][:, burn_in:, :], innov_target[:, burn_in:, :])
        elif owner == OWNER_STATE_ADAPTER:
            loss = F.mse_loss(out["live_pred"][:, burn_in:, :], o_next_seq[:, burn_in:, :]) + 1e-3 * (
                out["adapter_delta"][:, burn_in:, :] ** 2
            ).mean()
        else:
            if y_target is None:
                raise ValueError("y_target required for OWNER_Y_READOUT")
            loss = F.mse_loss(out["y_hat"][:, burn_in:, :], y_target[:, burn_in:, :])

        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(allowed), max_norm=2.0)
        active_lease.consume_step(model_tag=model_tag)
        optimizer.step()
        self.model_gradient_steps += 1
        return float(loss.detach().item())
