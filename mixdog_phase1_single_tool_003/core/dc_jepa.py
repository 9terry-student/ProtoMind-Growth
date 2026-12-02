"""DC-JEPA candidate (G-MIXDOG-07)."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm


MIN_GAIN = 0.05
TAU = 0.25


def standardize(raw):
    raw = raw - raw.mean()
    var = raw.square().mean()
    return raw / torch.where(var > 0, var, 1.0).sqrt()


def conv_pool(obs, conv):
    pixels = obs.shape[-1]
    h = conv(obs.reshape(-1, 1, pixels)).relu()
    pos = torch.linspace(-1, 1, pixels, dtype=h.dtype, device=h.device)
    com = (h @ pos) / (h.sum(dim=-1) + 1e-9)
    pooled = torch.cat((h.amax(dim=-1), h.mean(dim=-1), com), dim=-1)
    return pooled.reshape(*obs.shape[:-1], pooled.shape[-1])


class DCJEPA(nn.Module):
    def __init__(self, channels, n_actions):
        super().__init__()
        self.conv = nn.Conv1d(1, channels, kernel_size=15, padding=7)
        self.hidden = nn.Linear(3 * channels, 32)
        self.head = weight_norm(nn.Linear(32, 1))
        identity = torch.expm1(torch.tensor(1.0 - MIN_GAIN)).log()
        self.alpha = nn.Parameter(identity.repeat(n_actions))
        self.shift = nn.Parameter(torch.zeros(n_actions))
        self.requires_grad_(False)

    def pool(self, obs):
        return conv_pool(obs, self.conv)

    def features(self, obs):
        return F.silu(self.hidden(self.pool(obs)))

    def raw(self, obs):
        return self.head(self.features(obs)).squeeze(-1)

    def forward(self, obs):
        return standardize(self.raw(obs))

    def operators(self):
        return MIN_GAIN + F.softplus(self.alpha), self.shift

    def decay_parameters(self):
        return (*self.conv.parameters(), *self.hidden.parameters())


class LossTerms(NamedTuple):
    total: torch.Tensor
    rollout_mse: torch.Tensor
    action_nce: torch.Tensor
    state_nce: torch.Tensor
    decay: torch.Tensor


def dc_jepa_loss(z, actions, gains, shifts, decay_parameters=(), *,
                 lambda_nce=1.0, weight_decay=1e-4, tau=TAU, state_mode="ep_ac", k_roll=3):
    """Loss on standardised episodes; ablations use the same objective entry."""
    if k_roll not in (1, 3) or actions.shape[1] < k_roll:
        raise ValueError("Invalid rollout horizon")
    if state_mode not in ("ep_ac", "orig"):
        raise ValueError("Unknown state contrast")
    weights = (1.0, 0.5, 0.25)[:k_roll]
    pred = z
    mses = []
    for k in range(1, k_roll + 1):
        a = actions[:, k - 1:]
        pred = gains[a] * pred[:, :-1] + shifts[a]
        mses.append((pred - z[:, k:]).square().mean())
    mse = torch.stack(mses)

    action_nce = state_nce = z.new_zeros(())
    if lambda_nce:
        source, target = z[:, :-1].flatten(), z[:, 1:].flatten()
        a = actions.flatten()
        energy_scale = 2 * tau**2
        proposals = source[:, None] * gains + shifts
        logits = -(target[:, None] - proposals).square() / energy_scale
        action_nce = F.cross_entropy(logits, a)
        prediction = proposals.gather(1, a[:, None]).squeeze(1)
        if state_mode == "ep_ac":
            counts = torch.bincount(a, minlength=gains.numel())
            mean = target.new_zeros(gains.numel()).scatter_add(0, a, target) / counts.clamp_min(1)
            target = (target - mean[a]).reshape_as(actions)
            prediction = (prediction - mean[a]).reshape_as(actions)
            scores = -(target[:, None, :] - prediction[:, :, None]).square() / energy_scale
            state_nce = (torch.logsumexp(scores, dim=-1) - scores.diagonal(dim1=-2, dim2=-1)).mean()
        else:
            for action in range(gains.numel()):
                ix = a == action
                y, mu = target[ix], prediction[ix]
                scores = -(y[None, :] - mu[:, None]).square() / energy_scale
                state_nce = state_nce + (torch.logsumexp(scores, dim=1) - scores.diagonal()).sum()
            state_nce = state_nce / a.numel()

    decay = (weight_decay / 2) * sum((p.square().sum() for p in decay_parameters), z.new_zeros(()))
    total = mse @ z.new_tensor(weights) + lambda_nce * (action_nce + state_nce) + decay
    return LossTerms(total, mse, action_nce, state_nce, decay)
