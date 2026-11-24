"""Simulator and evaluator-only metadata. Agent never receives a simulator handle."""
import copy

import numpy as np

OBS = 6
ACTIONS = 5
EPISODE = 32


class World:
    def __init__(self, kind, seed, variant=0):
        if kind not in ("E0", "E1"):
            raise ValueError(kind)
        self.kind = kind
        self.seed = seed
        self.variant = variant
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.state = self.rng.uniform(-1, 1, 5)
        self.mode = int(self.rng.choice([-1, 1]))
        self.tick = 0
        return self._observe(0)

    def clone(self):
        """Research only. Copies both simulator state and future noise stream."""
        return copy.deepcopy(self)

    def _observe(self, noise_gain):
        x, y, z, u, v = self.state
        raw = np.array([x, y, z, u, v, 0.45*x*y + 0.45*z])
        if self.kind == "E1":
            raw[4] = 0.35*y*u  # v and the regime are unobserved
            noise = self.rng.standard_normal(6)
            raw += 0.035*noise
            raw[5] += noise_gain*noise[5]
        return raw.astype(np.float32)

    def step(self, action):
        if not 0 <= action < ACTIONS:
            raise ValueError(action)
        x, y, z, u, v = self.state
        gain = (1., 0.84, 1.14)[self.variant]
        noise = 0.
        if self.kind == "E0":
            moves = (
                (0.46, 0.23*x, -0.10*y, 0., 0.),
                (-0.42, -0.25*x, 0.15*y, 0.14, 0.),
                (0.10*y, 0.47 if x >= 0 else -0.47, 0.34, 0., -0.13),
                (0.10*y, 0.42 if x >= -0.22 else -0.42, -0.34, 0., 0.18),
                (0., 0., 0.18*x, -0.39, 0.37*y),
            )
            self.state = np.clip(0.8*self.state + gain*np.array(moves[action]), -1.3, 1.3)
        else:
            shock, flip = self.rng.random(2)
            if flip < 0.05 or (self.tick + 1) % 19 == 0:
                self.mode *= -1
            moves = (
                (0.50, -0.12, 0.16*y, 0.05, 0.),
                (-0.52, 0.16, -0.16*y, -0.05, 0.),
                (0.12*y, 0.61*self.mode, 0.34 if x > 0 else -0.34, 0.1, 0.25),
                (0.10*y, 0.54*self.mode, 0.34 if x > 0.22 else -0.34, -0.1, -0.25),
                (0., 0.04, 0., 0.16, 0.22),
            )
            coupling = np.array([0.16*np.sin(y), 0.16*v, 0.2*np.sin(x*u), 0.17*z*y, 0.06*self.mode])
            self.state = np.tanh(1.07*self.state + gain*np.array(moves[action]) + coupling)
            if shock < 0.035:
                self.state[2] *= -1
            noise = 0.96 if action == 4 else 0.
        self.tick += 1
        return self._observe(noise)

    def audit(self, action):
        """Categories for post-hoc evaluation. Call before step."""
        pattern = ("noise" if self.kind == "E1" and action == 4 else
                   "predictable_rare" if action == 2 and self.state[0] > 0.42 else
                   "similar_shifted" if action == 3 else "common")
        return pattern, int(self.mode)

