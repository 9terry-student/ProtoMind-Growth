"""Synthetic evaluators. This module is never imported from learner code."""
from __future__ import annotations

import numpy as np


class SteerableCausalWorld:
    WIDTH = ACTIONS = 6

    def __init__(self, seed, regime):
        self.rng = np.random.default_rng(seed)
        self.regime = regime
        self.x1, self.x2, self.target, *_ = map(int, self.rng.permutation(self.WIDTH))
        a, b, c, d, self.read, self.neutral = map(int, self.rng.permutation(self.ACTIONS))
        self.steer = {a: (self.x1, -1), b: (self.x1, 1),
                      c: (self.x2, -1), d: (self.x2, 1)}
        self.slope = float(self.rng.choice([-1, 1]) * self.rng.uniform(0.64, 0.73))

    def case(self):
        u = self.rng.choice([-1, 1], 2)
        start = self.rng.uniform(-0.38, 0.38, self.WIDTH)
        start[[self.x1, self.x2]] = u * self.rng.uniform(0.48, 0.73, 2)
        return u, start

    def reset(self, case=None):
        self.u, self.state = self.case() if case is None else case
        self.state = self.state.copy()
        return self.state.tolist()

    def step(self, action):
        nxt = 0.78 * self.state
        nxt += self.rng.normal(0, 0.012, self.WIDTH)
        if action in self.steer and self.regime != "PASSIVE_PROXY":
            sensor, direction = self.steer[action]
            nxt[sensor] += direction * 1.27
        if action == self.read:
            effective_inputs = self.state[[self.x1, self.x2]] if self.regime == "DIRECT_2D" else self.u
            nxt[self.target] += self.slope * np.prod(np.where(effective_inputs >= 0, 1, -1))
        self.state = nxt
        return nxt.tolist()

    def oracle_sensor_interaction(self):
        # Fixed U, all other state and probe action; noise is mean zero.
        return 4 * self.slope if self.regime == "DIRECT_2D" else 0.0


class HierarchicalRelationalWorld:
    WIDTH = 7
    ACTIONS = 4

    def __init__(self, seed, *, layout_seed=None, transfer=False):
        self.rng = np.random.default_rng(seed)
        layout = np.random.default_rng(seed if layout_seed is None else layout_seed)
        self.x1, self.x2, self.x3, self.a_output, self.b_output, self.unrelated, self.distractor = (
            map(int, layout.permutation(self.WIDTH)))
        self.a_probe, self.b_probe, self.unrelated_probe, self.quiet = map(int, layout.permutation(self.ACTIONS))
        self.a_scale = float(layout.choice([-1, 1]) * layout.uniform(0.65, 0.90))
        self.b_scale = float(layout.choice([-1, 1]) * layout.uniform(0.65, 0.90))
        self.transfer = transfer
        self.phase = 1

    def case(self, signs=None):
        if signs is None:
            signs = self.rng.choice([-1, 1], 3)
        state = self.rng.uniform(-0.30, 0.30, self.WIDTH)
        amplitude = self.rng.uniform(0.25, 1.05, 3)
        if self.transfer:
            amplitude = self.rng.uniform(0.16, 1.35, 3)
            state[self.distractor] += 0.6 * signs[0]
        state[[self.x1, self.x2, self.x3]] = np.asarray(signs) * amplitude
        return state

    def reset(self, state=None):
        self.state = self.case() if state is None else np.asarray(state).copy()
        self.z_true = self._latent(self.state)
        return self.state.tolist()

    def _latent(self, state):
        x1, x2 = [1 if state[s] >= 0 else -1 for s in (self.x1, self.x2)]
        if self.phase == 1:
            return x1 * x2
        return 1 if x1 == x2 == 1 else -1

    def step(self, action):
        # The feature persists within a context; neither it nor the Law A response is a pre-probe readout.
        nxt = self.state + self.rng.normal(0, 0.032 if self.transfer else 0.018, self.WIDTH)
        if action == self.a_probe:
            nxt[self.a_output] += self.a_scale * self.z_true
        if action in (self.b_probe, self.quiet):
            direction = 1 if action == self.b_probe else -1
            nxt[self.b_output] += direction * self.b_scale * self.z_true * (1 if self.state[self.x3] >= 0 else -1)
        if action == self.unrelated_probe:
            nxt[self.unrelated] += 0.55 * (1 if self.state[self.x3] >= 0 else -1)
        self.state = nxt
        return nxt.tolist()
