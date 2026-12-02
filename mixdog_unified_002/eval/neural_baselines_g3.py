from __future__ import annotations

"""Strong neural baseline for proposed G-MIXDOG-03 (0 gradient steps executed prior to approval).

Fixes UFR-001's weak GRU baseline criticism by providing a tuned residual GRU sequence world model
with LayerNorm, residual skip connection, and full-rank observable prediction, strictly gated by
the same GradientAuthorityLedger lease as NeuralESLSG3.
"""

from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from mixdog_unified_002.core.gradient_ledger import ActiveLease, require_active_lease


class TunedResidualGRUBaselineG3(nn.Module):
    """Strong sequential neural baseline (LayerNorm + Residual GRU + full-rank observable projection)."""

    def __init__(
        self,
        obs_dim: int = 16,
        action_dim: int = 4,
        hidden_dim: int = 48,
        y_dim: int = 1,
        seed: int = 0,
    ) -> None:
        super().__init__()
        torch.manual_seed(int(seed))
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.model_gradient_steps: int = 0

        self.in_proj = nn.Linear(obs_dim + action_dim, hidden_dim)
        self.in_ln = nn.LayerNorm(hidden_dim)
        self.gru = nn.GRU(input_size=hidden_dim, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        self.out_ln = nn.LayerNorm(hidden_dim)
        self.delta_head = nn.Linear(hidden_dim, obs_dim)
        self.y_head = nn.Linear(hidden_dim, y_dim)

    def forward(
        self,
        o_seq: torch.Tensor,
        a_seq: torch.Tensor,
        h0: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Accepts (B, T, d) or (B, d) tensors and predicts next observation via residual skip."""
        squeeze = False
        if o_seq.ndim == 2:
            o_seq = o_seq.unsqueeze(1)
            a_seq = a_seq.unsqueeze(1)
            squeeze = True
        x = torch.cat([o_seq, a_seq], dim=-1)
        x_emb = F.gelu(self.in_ln(self.in_proj(x)))
        gru_out, hn = self.gru(x_emb, h0)
        h = self.out_ln(gru_out + x_emb)
        pred_next = o_seq + self.delta_head(h)
        y_pred = self.y_head(h.detach())
        if squeeze:
            return {"h": h.squeeze(1), "pred_next": pred_next.squeeze(1), "y_pred": y_pred.squeeze(1), "hn": hn}
        return {"h": h, "pred_next": pred_next, "y_pred": y_pred, "hn": hn}

    def train_step(
        self,
        lease: Optional[ActiveLease],
        path_id: str,
        model_tag: str,
        optimizer: torch.optim.Optimizer,
        o_seq: torch.Tensor,
        a_seq: torch.Tensor,
        o_next_seq: torch.Tensor,
    ) -> float:
        active = require_active_lease(lease, path_id=path_id)
        active.consume_step(model_tag=model_tag)
        optimizer.zero_grad(set_to_none=True)
        out = self.forward(o_seq, a_seq)
        loss = F.mse_loss(out["pred_next"], o_next_seq)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
        optimizer.step()
        self.model_gradient_steps += 1
        return float(loss.detach().item())
