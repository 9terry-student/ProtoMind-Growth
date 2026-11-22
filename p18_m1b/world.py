"""Evaluator-only worlds and reset cases for online intervention development."""
from __future__ import annotations

import numpy as np


class ConceptActionWorld:
    WIDTH = 9
    ACTIONS = 8

    def __init__(self, seed, regime, *, layout_seed=None):
        self.rng = np.random.default_rng(seed)
        layout = np.random.default_rng(seed if layout_seed is None else layout_seed)
        self.x1, self.x2, self.x3, self.x4, self.a, self.b, self.c, self.one, self.two = map(
            int, layout.permutation(self.WIDTH))
        a, b, c, d, self.a_probe, self.up, self.down, self.reference = map(int, layout.permutation(self.ACTIONS))
        self.steer = {a: (self.x1, -1), b: (self.x1, 1), c: (self.x2, -1), d: (self.x2, 1)}
        self.regime = regime
        self.reversed_structure = regime == "AND_TO_XOR"
        self.effect_signs = layout.choice([-1, 1], 3)
        self.noise = 0.018

    def case(self, *, shifted_distribution=False):
        signs = self.rng.choice([-1, 1], 4, p=[0.38, 0.62] if shifted_distribution else None)
        state = self.rng.uniform(-0.34, 0.34, self.WIDTH)
        state[[self.x1, self.x2, self.x3, self.x4]] = signs * self.rng.uniform(
            0.42 if not shifted_distribution else 0.52, 0.82 if not shifted_distribution else 1.0, 4)
        return state

    def reset(self, case=None):
        self.state = self.case() if case is None else np.copy(case)
        self.u = np.sign(self.state[[self.x1, self.x2]])
        return self.state.tolist()

    def shift(self):
        if self.regime in ("XOR_TO_AND", "AND_TO_XOR"):
            self.reversed_structure = not self.reversed_structure

    def expected_delta(self, action):
        delta = np.zeros(self.WIDTH)
        x1, x2 = self.u if self.regime == "STEERABLE_PROXY" else np.sign(self.state[[self.x1, self.x2]])
        s3, s4 = np.sign(self.state[[self.x3, self.x4]])
        z = (1 if x1 == x2 == 1 else -1) if self.reversed_structure else x1 * x2
        if action in self.steer:
            sensor, direction = self.steer[action]
            delta[sensor] = direction * 0.78 - self.state[sensor]
        if action == self.a_probe:
            delta[self.a] = 0.78 * z * self.effect_signs[0]
        if action in (self.up, self.down):
            sign = 1 if action == self.up else -1
            delta[self.b] = sign * 0.81 * z * s3 * self.effect_signs[1]
            delta[self.c] = sign * 0.73 * z * s4 * self.effect_signs[2]
        if action == self.reference:
            delta[self.one] = 0.58 * s3
            delta[self.two] = 0.65 * s3 * s4
        return delta

    def step(self, action):
        self.state = self.state + self.expected_delta(action) + self.rng.normal(0, self.noise, self.WIDTH)
        return self.state.tolist()

    def truth(self):
        return {"source": f"{self.a_probe}:{self.a}", "independent": f"{self.reference}:{self.two}",
                "unrelated_1d": f"{self.reference}:{self.one}", "raw_inputs": [self.x1, self.x2],
                "upper": [f"{act}:{target}" for act in (self.up, self.down) for target in (self.b, self.c)],
                "goals": [self.b, self.c]}
