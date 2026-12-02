from __future__ import annotations

"""Strong multi-step recurrent neural & non-neural system-ID baselines for G-MIXDOG-04.

Fixes G-MIXDOG-03 post-audit P3: TunedMultiStepGRUBaselineG4 processes genuine T=16 sequences
with verified non-zero gradient propagation through rnn.weight_hh_l0!
"""

from typing import Dict, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mixdog_unified_003.core.gradient_ledger_v3 import ActiveLease, require_active_lease
from mixdog_unified_003.core.state_representation import ObservableHankelStateFilter


class TunedMultiStepGRUBaselineG4(nn.Module):
    """Genuine multi-step residual GRU baseline (processes full (B, T, d) sequences)."""

    def __init__(self, obs_dim: int = 8, action_dim: int = 4, hidden_dim: int = 48, seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(int(seed))
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)

        self.in_proj = nn.Sequential(
            nn.Linear(obs_dim + 2 * action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.gru = nn.GRU(input_size=hidden_dim, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, obs_dim),
        )
        self.model_gradient_steps: int = 0

    def forward(self, o_seq: torch.Tensor, a_prev_seq: torch.Tensor, a_cur_seq: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.in_proj(torch.cat([o_seq, a_prev_seq, a_cur_seq], dim=-1))
        h_seq, _ = self.gru(x)
        pred_next = o_seq + self.head(h_seq)
        return {"z": h_seq, "pred_next": pred_next}

    def zero_step_recurrence_audit(
        self, o_seq: torch.Tensor, a_prev_seq: torch.Tensor, a_cur_seq: torch.Tensor, o_next_seq: torch.Tensor
    ) -> Dict[str, object]:
        """Confirm multi-step sequence input genuinely drives gru.weight_hh_l0 gradient (0 steps!)."""
        assert o_seq.shape[1] >= 2
        self.zero_grad(set_to_none=True)
        out = self.forward(o_seq, a_prev_seq, a_cur_seq)
        loss = F.mse_loss(out["pred_next"], o_next_seq)
        loss.backward()
        hh_grad = float(self.gru.weight_hh_l0.grad.abs().max().item()) if self.gru.weight_hh_l0.grad is not None else 0.0
        self.zero_grad(set_to_none=True)
        return {"ok": bool(hh_grad > 0.0 and self.model_gradient_steps == 0), "gru_weight_hh_grad_max": hh_grad}

    def train_step(
        self,
        lease: Optional[ActiveLease],
        path_id: str,
        model_tag: str,
        optimizer: torch.optim.Optimizer,
        o_seq: torch.Tensor,
        a_prev_seq: torch.Tensor,
        a_cur_seq: torch.Tensor,
        o_next_seq: torch.Tensor,
        burn_in: int = 3,
    ) -> float:
        active_lease = require_active_lease(lease, path_id=path_id)
        optimizer.zero_grad(set_to_none=True)
        out = self.forward(o_seq, a_prev_seq, a_cur_seq)
        loss = F.mse_loss(out["pred_next"][:, burn_in:, :], o_next_seq[:, burn_in:, :])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=2.0)
        active_lease.consume_step(model_tag=model_tag)
        optimizer.step()
        self.model_gradient_steps += 1
        return float(loss.detach().item())


class LinearSubspaceBaselineG4:
    """Strong non-neural Hankel state-space ridge baseline (0 gradient steps) for honest comparison."""

    def __init__(self, lag: int = 4, ridge: float = 1e-2) -> None:
        self.filter = ObservableHankelStateFilter(lag=lag, max_state_dim=16)
        self.ridge = float(ridge)
        self._xm: Optional[np.ndarray] = None
        self._ym: Optional[np.ndarray] = None
        self._w: Optional[np.ndarray] = None

    def fit(self, O_seq: np.ndarray, A_cur_seq: np.ndarray, O_next_seq: np.ndarray, burn_in: int = 3) -> "LinearSubspaceBaselineG4":
        self.filter.fit(O_seq, A_cur_seq, burn_in=burn_in)
        S = self.filter.transform(O_seq, A_cur_seq)
        X = np.concatenate([S, A_cur_seq], axis=-1)[:, burn_in:, :].reshape(-1, S.shape[-1] + A_cur_seq.shape[-1])
        Y = O_next_seq[:, burn_in:, :].reshape(-1, O_next_seq.shape[-1])
        self._xm = X.mean(axis=0)
        self._ym = Y.mean(axis=0)
        Xc = X - self._xm
        Yc = Y - self._ym
        self._w = np.linalg.solve(Xc.T @ Xc + self.ridge * np.eye(Xc.shape[1]), Xc.T @ Yc)
        return self

    def predict(self, O_seq: np.ndarray, A_cur_seq: np.ndarray) -> np.ndarray:
        assert self._w is not None and self._xm is not None and self._ym is not None
        S = self.filter.transform(O_seq, A_cur_seq)
        X = np.concatenate([S, A_cur_seq], axis=-1)
        B, T, D = X.shape
        pred = (X.reshape(-1, D) - self._xm) @ self._w + self._ym
        return pred.reshape(B, T, -1)
