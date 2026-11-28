"""Stateful, stateless and monolithic CPU learners over the same sensory interface."""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from world_sfk import READ, seed

BUS = 12
VAR = 0.20
HORIZONS = (1, 4, 12)


def trace_of(obs, act):
    current = obs[:, :-1]
    previous = torch.cat((torch.zeros_like(act[:, :1]), act[:, :-1]), dim=1)
    fast = slow = current[:, 0]
    fs, ss = [], []
    for value in current.unbind(dim=1):
        fast = 0.5 * fast + 0.5 * value
        slow = 0.85 * slow + 0.15 * value
        fs.append(fast)
        ss.append(slow)
    return torch.cat((current, torch.stack(fs, 1), torch.stack(ss, 1), act, previous), dim=-1)


def recurrence(inputs, width):
    gru = nn.GRU(inputs, width, batch_first=True)
    with torch.no_grad():
        gru.bias_ih_l0[width:2 * width] = torch.linspace(0.0, 3.0, width)
    return gru


class Parent(nn.Module):
    def __init__(self, kind, root):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            # For the objective comparison the recurrent initial conditions coincide.
            torch.manual_seed(seed("parent_init", root, "state" if kind == "state" else kind))
            self.kind = kind
            self.cell = recurrence(7, 20) if kind == "state" else None
            width = 64 if kind == "wide_trace" else 20
            self.project = (nn.Linear(20, BUS) if self.cell is not None else
                            nn.Sequential(nn.Linear(18, width), nn.Tanh(), nn.Linear(width, BUS)))
            self.read = nn.ModuleList(nn.Sequential(nn.Linear(BUS + 3, 24), nn.Tanh(), nn.Linear(24, 4))
                                      for _ in HORIZONS)

    def state(self, obs, act, trace=None):
        if self.cell is None:
            return self.project(trace if trace is not None else trace_of(obs, act))
        previous = torch.cat((torch.zeros_like(act[:, :1]), act[:, :-1]), dim=1)
        state, _ = self.cell(torch.cat((obs[:, :-1], previous), dim=-1))
        return self.project(state)

    def forecast(self, state, act, horizon_index=0):
        return self.read[horizon_index](torch.cat((state, act), dim=-1))


class Child(nn.Module):
    def __init__(self, kind, root):
        super().__init__()
        self.kind = kind
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed("child_init", root, kind))
            self.cell = recurrence(7 + BUS, 36 if kind == "wide" else 20) if kind in ("state", "wide") else None
            self.project = None
            if kind == "trace":
                self.project = nn.Sequential(nn.Linear(18, 40), nn.Tanh(), nn.Linear(40, 20), nn.Tanh())
            if kind == "window":
                self.project = nn.Sequential(nn.Linear(32 * 7, 11), nn.Tanh(), nn.Linear(11, 20), nn.Tanh())
            width = 36 if kind == "wide" else 20
            self.read = nn.Sequential(nn.Linear(width + 7, 26), nn.Tanh(), nn.Linear(26, 4))
            nn.init.zeros_(self.read[-1].weight)
            nn.init.zeros_(self.read[-1].bias)

    def forward(self, obs, act, bus=None, trace=None):
        local = torch.cat((obs[:, :-1], act), dim=-1)
        if self.cell is not None:
            if bus is None:
                bus = local.new_zeros((*local.shape[:-1], BUS))
            state, _ = self.cell(torch.cat((local, bus), dim=-1))
        elif self.kind == "trace":
            state = self.project(trace if trace is not None else trace_of(obs, act))
        else:
            history = F.pad(local, (0, 0, 31, 0)).unfold(1, 32, 1).flatten(-2)
            state = self.project(history)
        return self.read(torch.cat((state, local), dim=-1))


def sensory_loss(prediction, target, act):
    weight = 1.0 + 3.0 * (act[..., 2:3].abs() > 0.80).to(act.dtype)
    return ((prediction - target).square() * weight).mean()


def parent_loss(parent, obs, act, multi, trace):
    state = parent.state(obs, act, trace)
    loss = sensory_loss(parent.forecast(state, act), obs[:, 1:], act)
    if multi:
        for i, h in enumerate(HORIZONS[1:], start=1):
            end = act.shape[1] - h + 1
            pred = parent.forecast(state[:, :end], act[:, :end], horizon_index=i)
            loss = loss + 0.3 * sensory_loss(pred, obs[:, h:], act[:, :end])
    return loss


def fixed_nll(mse):
    return (math.log(2 * math.pi * VAR) + mse / VAR) * 0.5


def scores(pred, obs, *, query=True):
    target = obs[:, 1:]
    if query:
        pred, target = pred[:, READ], target[:, READ]
    mse = float((pred - target).square().mean())
    var = float((target - target.mean(dim=(0, 1), keepdim=True)).square().mean())
    return {"nll": fixed_nll(mse), "mse": mse, "nmse": mse / max(var, 1e-12)}
